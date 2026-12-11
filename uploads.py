import settings  # noqa: F401 - initialize runtime settings before numerical imports
import csv
from pathlib import Path
from datetime import datetime
import json
import re
import uuid
import numpy as np
from PIL import Image, ImageOps
from settings import class_info
from explain import gradcam, decompose, pressure_ig, save_explanations

from model_service import CAM_LAYER, FUSION_LABEL, VISION_LABEL

MODEL_LABELS = {"vision": VISION_LABEL, "fusion": FUSION_LABEL}
from pressure_io import PRESSURE_EXTENSIONS as PRESSURE_EXTENSIONS
from pressure_io import read_document_for_photo, parse_tables, Table

PRESSURE_HEADERS = ("Array index", "Fx (N)", "Fy (N)", "Fz (N)")


def numeric_array(value, shape, name):
    arr = np.asarray(value)
    if arr.shape != shape or arr.dtype.kind not in "ifu" or not np.isfinite(arr).all():
        raise ValueError(
            f"{name} must be a finite numerical array of shape {shape}; nulls, booleans, and strings are not accepted."
        )
    result = arr.astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError(name + " exceeds the float32 numerical range.")
    return result


def parse_pressure_table(rows, *, from_csv=False):
    return parse_tables([Table("pressure table", rows)]).data


def read_pressure(path, image_stem, confirmed, *, return_audit=False):
    extracted = read_document_for_photo(path, image_stem, confirmed)
    data = extracted.data
    if "point_forces_N" in data:
        xyz = numeric_array(data["point_forces_N"], (25, 3), "point_forces_N")
        norm = np.linalg.norm(xyz, axis=1, keepdims=True)
        points = np.concatenate(
            (
                xyz,
                norm,
                np.linalg.norm(xyz[:, :2], axis=1, keepdims=True),
                np.maximum(xyz[:, 2:3], 0),
                (norm >= 0.1).astype(np.float32),
                norm / max(float(norm.sum()), 1e-8),
                xyz / np.maximum(norm, 1e-8),
            ),
            axis=1,
        )
    else:
        if data.get("feature_schema") != "point_features_v2_25x11":
            raise ValueError(
                "Precomputed 25 × 11 features require feature_schema=point_features_v2_25x11. Alternatively, provide 25 × 3 raw point forces."
            )
        points = numeric_array(data.get("point_features"), (25, 11), "point_features")
    if "global_force_N" in data:
        glob = numeric_array(data["global_force_N"], (3,), "global_force_N")
        glob = np.append(glob, np.linalg.norm(glob)).astype(np.float32)
    else:
        glob = numeric_array(data.get("global_features"), (4,), "global_features")
    points = numeric_array(points, (25, 11), "Point features")
    glob = numeric_array(glob, (4,), "Global force")
    audit = {
        "summary": data["_import_summary"],
        "point_forces_N": points[:, :3].tolist(),
        "global_force_N": glob[:3].tolist(),
    }
    return (points, glob, audit) if return_audit else (points, glob)


class UploadService:
    def __init__(self, service):
        self.service = service
        self.root = service.storage.root / "uploads"
        self.root.mkdir(exist_ok=True)

    def get(self, upload_id):
        if not isinstance(upload_id, str) or not re.fullmatch("[a-f0-9]{32}", upload_id):
            raise ValueError("Invalid upload ID.")
        path = self.root / upload_id / "upload.json"
        if not path.is_file():
            raise ValueError("Upload record not found. Please upload the files again.")
        return json.loads(path.read_text(encoding="utf-8"))

    def register(self, image_path, mode, pressure_path=None, confirmed=False):
        if mode not in MODEL_LABELS:
            raise ValueError("Invalid recognition mode.")
        if not image_path:
            raise ValueError("Upload a photo of a single fish first.")
        path = Path(image_path)
        if path.stat().st_size > 20 * 1024 * 1024:
            raise ValueError("The photo must be no larger than 20 MB.")
        try:
            with Image.open(path) as source:
                if source.width * source.height > 30_000_000:
                    raise ValueError("The photo must contain no more than 30 million pixels.")
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, Image.DecompressionBombError):
            raise ValueError("The photo could not be decoded. Upload a valid image file.") from None
        points = glob = audit = None
        if mode == "fusion":
            points, glob, audit = read_pressure(
                pressure_path, path.stem, confirmed, return_audit=True
            )
        uid = uuid.uuid4().hex
        folder = self.root / uid
        folder.mkdir()
        image.save(folder / "image.png")
        if mode == "fusion":
            np.savez_compressed(folder / "pressure.npz", points=points, global_features=glob)
            (folder / "pressure_import.json").write_text(
                json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            (folder / ("pressure_source" + Path(pressure_path).suffix.lower())).write_bytes(
                Path(pressure_path).read_bytes()
            )
            with (folder / "pressure_import.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(PRESSURE_HEADERS)
                writer.writerows((i, *row) for i, row in enumerate(audit["point_forces_N"]))
                writer.writerow(("Global", *audit["global_force_N"]))
        manifest = {
            "upload_id": uid,
            "image_name": path.name,
            "inference_mode": mode,
            "model_label": MODEL_LABELS[mode],
            "pairing_confirmed": bool(confirmed) if mode == "fusion" else False,
        }
        if audit:
            manifest.update(
                pressure_import=audit["summary"],
                pressure_review_required=bool(audit["summary"]["review_required"]),
                pressure_review_confirmed=False,
            )
        (folder / "upload.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return manifest

    def review_pressure(self, upload_id):
        self.get(upload_id)
        folder = self.root / upload_id
        audit = json.loads((folder / "pressure_import.json").read_text(encoding="utf-8"))
        return audit, str(folder / "pressure_import.csv")

    def confirm_pressure(self, upload_id):
        manifest = self.get(upload_id)
        manifest["pressure_review_confirmed"] = True
        (self.root / upload_id / "upload.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return manifest

    def analyze(self, upload_id):
        manifest = self.get(upload_id)
        mode = manifest["inference_mode"]
        service = self.service
        if manifest.get("pressure_review_required") and not manifest.get(
            "pressure_review_confirmed"
        ):
            raise ValueError(
                "Review the extracted pressure table and explicitly confirm it in the input box before fusion inference."
            )
        with service.lock:
            model = service.models.deployed()
            folder = self.root / upload_id
            if mode == "vision":
                state = model.forward_vision(folder / "image.png")
            else:
                with np.load(folder / "pressure.npz", allow_pickle=False) as raw:
                    state = model.forward(
                        {
                            "image_path": folder / "image.png",
                            "points": raw["points"],
                            "glob": raw["global_features"],
                        }
                    )
            p = state["probabilities"]
            pred = int(p.argmax())
            rival = int(np.argsort(p)[-2])
            contribution = ig = None
            if mode == "fusion":
                visual = int(state["baseline_probabilities"].argmax())
                rival = visual if visual != pred else rival
                contribution = decompose(model, state, pred, rival)
                ig = pressure_ig(model, state, pred, rival, int(service.cfg.get("ig_steps", 64)))
            cam = gradcam(model, state, pred)
            sample_id = "upload-" + upload_id
            rid, out = service.storage.new_folder("upload-" + upload_id[:8])
            save_explanations(out, state, cam, contribution, ig)
            result = {
                "record_id": rid,
                "created_at": datetime.now().astimezone().isoformat(),
                "sample_id": sample_id,
                **manifest,
                "model_label": MODEL_LABELS[mode],
                "data_source": "uploaded_new_image",
                "deployment_policy": "New uploads use the deployed checkpoint from the fixed training/validation/test split.",
                "true_class": None,
                "outcome_group": "unlabeled",
                "prediction": class_info(pred),
                "predicted_probability": float(p[pred]),
                "probabilities": [
                    dict(
                        **class_info(i),
                        probability=float(p[i]),
                        **(
                            {"vision_probability": float(p[i])}
                            if mode == "vision"
                            else {
                                "fusion_probability": float(p[i]),
                                "vision_probability": float(state["baseline_probabilities"][i]),
                            }
                        ),
                    )
                    for i in range(6)
                ],
                "gradcam": {
                    "target": ("vision-only" if mode == "vision" else "fusion")
                    + " predicted-class pre-Softmax logit",
                    "layer": CAM_LAYER,
                    "shape": list(cam.shape),
                    "model_input_size_wh": [224, 224],
                    "display_size_wh": list(state["image"].size),
                },
                "limitations": [
                    "The true class of a new upload is unknown. Prediction correctness or error correction cannot be assessed.",
                    "Probabilities are uncalibrated Softmax outputs over the six existing aquaculture classes.",
                    "Upload a single-fish image. Attribution does not establish meat-quality or physiological causation.",
                ],
                "checkpoint_sha256": {
                    k: v
                    for k, v in model.checkpoints.items()
                    if mode == "fusion" or k == "visual.pt"
                },
                "files": {
                    k: str(out / name)
                    for k, name in {
                        "original": "original.png",
                        "input_224": "input_224.png",
                        "gradcam": "gradcam_overlay.png",
                        "gradcam_224": "gradcam_overlay_224.png",
                        "gradcam_array": "gradcam_7x7.npy",
                    }.items()
                },
            }
            if mode == "fusion":
                (out / "pressure_import.csv").write_bytes(
                    (folder / "pressure_import.csv").read_bytes()
                )
                result["files"]["pressure_import"] = str(out / "pressure_import.csv")
                result.update(
                    visual_prediction=class_info(visual),
                    visual_predicted_probability=float(state["baseline_probabilities"][visual]),
                    comparison_class=class_info(rival),
                    modality_contributions=contribution,
                    pressure_attribution={
                        k: v for k, v in ig.items() if not isinstance(v, np.ndarray)
                    },
                    global_force_attributions=ig["global_attributions"].tolist(),
                )
                result["files"].update(
                    {
                        k: str(out / name)
                        for k, name in {
                            "pressure_plot": "pressure_importance.png",
                            "modality_plot": "modality_contributions.png",
                            "point_csv": "pressure_points.csv",
                            "pressure_arrays": "pressure_attributions.npz",
                        }.items()
                    }
                )
            result["report"] = (
                f"Model used: {result['model_label']}\n\nPrediction: {result['prediction']['name_en']}, probability {p[pred]:.2%}.\n\nNew uploaded sample; the true class is unknown. {result['deployment_policy']}"
            )
            (out / "report.md").write_text(result["report"], encoding="utf-8")
            service.storage.save_analysis(result, out)
            return result
