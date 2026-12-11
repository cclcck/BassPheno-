import settings  # noqa: F401 - initialize runtime settings before numerical imports
from datetime import datetime
from threading import RLock
import numpy as np
from settings import class_info
from data_loader import FishDataset
from model_service import ModelService, CAM_LAYER, FUSION_LABEL
from storage import Storage
from explain import gradcam, decompose, pressure_ig, save_explanations

LIMITATIONS = [
    "Probabilities are uncalibrated softmax outputs.",
    "Fusion Grad-CAM uses the paired force input and the fusion model's predicted class.",
    "Grad-CAM attributes the visual input. Anatomical claims require independent region annotations.",
    "Attributions explain the classification calculation. Causal claims about rearing conditions, meat quality, or physiology require separate evidence.",
    "Vision-only and fusion predictions use separately trained heads; their difference can reflect both the head and the force input.",
]


class AnalysisService:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dataset = FishDataset(cfg["project_root"])
        self.models = ModelService(self.dataset, cfg)
        self.storage = Storage(cfg["output_dir"])
        self.lock = RLock()
        from uploads import UploadService

        self.uploads = UploadService(self)

    def info(self):
        return {
            "configuration": FUSION_LABEL,
            "upload_modes": [
                "One photo uses the ConvNeXt-Tiny vision-only model.",
                "A photo and matching force file use BassVP-Net. The filenames or sample ID are checked for pairing.",
            ],
            "sample_count": len(self.dataset.rows),
            "classes": [class_info(i) for i in range(6)],
            "inputs": "224 x 224 RGB image; 25 x 11 pointwise force features; overall Fx, Fy, Fz, and resultant magnitude.",
            "dataset_policy": "The deployed checkpoints use the fixed split. Dataset records identify the training, validation, or test subset.",
            "upload_policy": "Uploads use the deployed checkpoints and have no known reference class.",
            "limitations": LIMITATIONS,
        }

    def analyze(self, sample_id):
        with self.lock:
            s = self.dataset.get(sample_id)
            model = self.models.deployed()
            state = model.forward(s)
            p = state["probabilities"]
            vp = state["baseline_probabilities"]
            pred = int(p.argmax())
            visual = int(vp.argmax())
            rival = visual if visual != pred else int(np.argsort(p)[-2])
            truth = s["true_index"]
            group = (
                "both_correct"
                if pred == truth and visual == truth
                else "corrected"
                if pred == truth
                else "introduced"
                if visual == truth
                else "both_wrong"
            )
            cam = gradcam(model, state, pred)
            contribution = decompose(model, state, pred, rival)
            ig = pressure_ig(model, state, pred, rival, int(self.cfg.get("ig_steps", 64)))
            rid, folder = self.storage.new_folder(sample_id)
            save_explanations(folder, state, cam, contribution, ig)
            evidence = {k: v for k, v in ig.items() if not isinstance(v, np.ndarray)}
            result = {
                "record_id": rid,
                "created_at": datetime.now().astimezone().isoformat(),
                "sample_id": sample_id,
                "dataset_split": s["dataset_split"],
                "model_label": FUSION_LABEL,
                "inference_mode": "fusion",
                "true_class": class_info(truth),
                "prediction": class_info(pred),
                "predicted_probability": float(p[pred]),
                "visual_prediction": class_info(visual),
                "visual_predicted_probability": float(vp[visual]),
                "outcome_group": group,
                "probabilities": [
                    dict(
                        **class_info(i),
                        fusion_probability=float(p[i]),
                        vision_probability=float(vp[i]),
                    )
                    for i in range(6)
                ],
                "comparison_class": class_info(rival),
                "modality_contributions": contribution,
                "pressure_attribution": evidence,
                "global_force_attributions": ig["global_attributions"].tolist(),
                "gradcam": {
                    "target": "predicted-class fusion pre-Softmax logit",
                    "layer": CAM_LAYER,
                    "shape": list(cam.shape),
                    "normalization": "ReLU then per-map maximum normalization",
                    "model_input_size_wh": [224, 224],
                    "display_size_wh": list(state["image"].size),
                    "display_mapping": "Bilinear full-frame CAM mapping to the original image size; model inference still uses the 224x224 full-frame resize.",
                },
                "checkpoint_sha256": model.checkpoints,
                "limitations": LIMITATIONS,
                "files": {
                    name: str(folder / file)
                    for name, file in {
                        "original": "original.png",
                        "input_224": "input_224.png",
                        "gradcam": "gradcam_overlay.png",
                        "gradcam_224": "gradcam_overlay_224.png",
                        "pressure_plot": "pressure_importance.png",
                        "modality_plot": "modality_contributions.png",
                        "point_csv": "pressure_points.csv",
                        "gradcam_array": "gradcam_7x7.npy",
                        "pressure_arrays": "pressure_attributions.npz",
                    }.items()
                },
            }
            result["report"] = evidence_report(result)
            (folder / "report.md").write_text(result["report"], encoding="utf-8")
            self.storage.save_analysis(result, folder)
            return result


def evidence_report(r):
    c = r["modality_contributions"]
    target = r["prediction"]["name_en"]
    rival = r["comparison_class"]["name_en"]
    points = ", ".join(x["point_id"] for x in r["pressure_attribution"]["top_points"])
    return (
        f"### Model evidence report: {r['sample_id']}\n\n"
        f"Fusion prediction: **{target}**, probability **{r['predicted_probability']:.2%}**.\n\n"
        f"Vision-only prediction: {r['visual_prediction']['name_en']}; known true class: {r['true_class']['name_en']}. "
        f"Fixed split: {r['dataset_split']}; outcome group: `{r['outcome_group']}`.\n\n"
        f"For {target} versus {rival}, the visual contribution, pressure contribution, and reference logit margin are "
        f"{c['visual_margin']:+.4f}, {c['pressure_margin']:+.4f}, and {c['reference_margin']:+.4f}, "
        f"with a total of {c['total_margin']:+.4f}. Positive values favor the target class; "
        "these are not percentage contributions.\n\n"
        f"Top five point-array IDs by absolute channel attribution: {points}. "
        f"Integrated-gradients completeness residual: {r['pressure_attribution']['completeness_residual']:+.6f}.\n\n"
        "Grad-CAM and pressure attribution explain responses to different inputs and do not establish "
        "meat-quality or physiological causes. This report is generated by the program, not by the language model."
    )
