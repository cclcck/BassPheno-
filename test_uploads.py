import settings  # noqa: F401 - initialize runtime settings before numerical imports
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from settings import load_config
from analysis_service import AnalysisService
from uploads import read_pressure


class UploadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cfg = load_config()
        cfg["output_dir"] = cls.temp.name
        cls.service = AnalysisService(cfg)
        data = cls.service.dataset
        cls.sample = data.get(data.rows[data.plan["test"][0]]["pair_id"])
        cls.model = cls.service.models.deployed()
        cls.expected = cls.model.forward(cls.sample)
        cls.pressure = Path(cls.temp.name) / "pressure.json"
        cls.payload = {
            "sample_id": cls.sample["image_path"].stem,
            "point_forces_N": cls.sample["points"][:, :3].tolist(),
            "global_force_N": cls.sample["glob"][:3].tolist(),
        }
        cls.pressure.write_text(json.dumps(cls.payload), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_raw_pressure_matches_training_features(self):
        points, glob = read_pressure(self.pressure, self.sample["image_path"].stem, True)
        np.testing.assert_allclose(points, self.sample["points"], atol=1e-6)
        np.testing.assert_allclose(glob, self.sample["glob"], atol=1e-6)

    def test_vision_upload_uses_vision_head_without_pressure(self):
        item = self.service.uploads.register(self.sample["image_path"], "vision")
        with patch.object(
            self.model,
            "pressure_embedding",
            side_effect=AssertionError(
                "\u7eaf\u89c6\u89c9\u4e0d\u5f97\u4f7f\u7528\u538b\u529b\u5206\u652f"
            ),
        ):
            r = self.service.uploads.analyze(item["upload_id"])
        self.assertEqual(r["inference_mode"], "vision")
        self.assertIsNone(r["true_class"])
        self.assertEqual(r["outcome_group"], "unlabeled")
        self.assertNotIn("pressure_attribution", r)
        self.assertTrue(all("fusion_probability" not in row for row in r["probabilities"]))
        np.testing.assert_allclose(
            [row["probability"] for row in r["probabilities"]],
            self.expected["baseline_probabilities"],
            atol=1e-7,
        )
        with (
            Image.open(r["files"]["gradcam"]) as image,
            Image.open(self.sample["image_path"]) as orig,
        ):
            self.assertEqual(image.size, orig.size)
        self.assertTrue(Path(r["files"]["gradcam_array"]).is_file())

    def test_fusion_upload_matches_fixed_split_paired_inference(self):
        item = self.service.uploads.register(
            self.sample["image_path"], "fusion", self.pressure, True
        )
        r = self.service.uploads.analyze(item["upload_id"])
        self.assertEqual(r["inference_mode"], "fusion")
        self.assertIsNone(r["true_class"])
        np.testing.assert_allclose(
            [row["probability"] for row in r["probabilities"]],
            self.expected["probabilities"],
            atol=1e-6,
        )
        self.assertTrue(r["pressure_attribution"]["completeness_ok"])
        self.assertTrue(Path(r["files"]["pressure_plot"]).is_file())

    def test_fusion_requires_pairing_and_valid_measurements(self):
        stem = self.sample["image_path"].stem
        for path, confirmed in [(None, True), (self.pressure, False)]:
            with self.assertRaises(ValueError):
                read_pressure(path, stem, confirmed)
        with self.assertRaises(ValueError):
            read_pressure(self.pressure, "different-fish", True)
        for value in (
            [[None] * 3] * 25,
            [[0] * 3] * 24,
            [[float("nan")] * 3] * 25,
            [[True] * 3] * 25,
        ):
            data = dict(self.payload, point_forces_N=value)
            bad = Path(self.temp.name) / "bad.json"
            bad.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_pressure(bad, stem, True)

    def test_uploaded_registry_rejects_arbitrary_paths(self):
        for uid in ("../config.json", "unknown", "/etc/passwd"):
            with self.assertRaises(ValueError):
                self.service.uploads.get(uid)

    def test_ocr_cannot_run_inference_before_confirmation(self):
        from types import SimpleNamespace

        data = dict(self.payload)
        data["_import_summary"] = {"review_required": True, "used_ocr": True}
        with patch("uploads.read_document_for_photo", return_value=SimpleNamespace(data=data)):
            item = self.service.uploads.register(
                self.sample["image_path"], "fusion", self.pressure, True
            )
        with self.assertRaisesRegex(ValueError, "confirm"):
            self.service.uploads.analyze(item["upload_id"])
        self.service.uploads.confirm_pressure(item["upload_id"])
        result = self.service.uploads.analyze(item["upload_id"])
        self.assertEqual(result["inference_mode"], "fusion")
        self.assertTrue(Path(result["files"]["pressure_import"]).is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
