import settings  # noqa: F401 - initialize runtime settings before numerical imports
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from app import prepare_message


class ComposerTests(unittest.TestCase):
    def setUp(self):
        self.register = Mock(
            return_value={
                "upload_id": "a" * 32,
                "model_label": "\u4ec5\u56fe\u50cf\u8bc6\u522b \xb7 ConvNeXt-Tiny",
            }
        )
        self.service = SimpleNamespace(uploads=SimpleNamespace(register=self.register))

    def test_photo_and_original_question_are_sent_together(self):
        text, selected, state = prepare_message(
            {
                "text": "\u8bf7\u91cd\u70b9\u89e3\u91ca\u8fd9\u5f20\u56fe\u7684\u70ed\u529b\u56fe",
                "files": ["new_fish.png"],
            },
            "3-51",
            None,
            self.service,
        )
        self.assertIn(
            "\u8bf7\u91cd\u70b9\u89e3\u91ca\u8fd9\u5f20\u56fe\u7684\u70ed\u529b\u56fe", text
        )
        self.assertIn("Uploaded photo:", text)
        self.assertIsNone(selected)
        self.assertEqual(state["active_upload"]["upload_id"], "a" * 32)
        self.register.assert_called_once_with("new_fish.png", "vision", None, False)

    def test_fusion_is_inferred_from_photo_and_pressure_file(self):
        for pressure in (
            "fish.json",
            "fish.xlsx",
            "fish.csv",
            "fish.txt",
            "fish.pdf",
            "fish.docx",
            "fish.xls",
            "fish.tsv",
        ):
            with self.subTest(pressure=pressure):
                self.register.reset_mock()
                prepare_message(
                    {
                        "text": "\u5206\u6790\u6307\u8179\u538b\u529b\u8d21\u732e",
                        "files": [pressure, "fish.jpg"],
                    },
                    None,
                    None,
                    self.service,
                )
                self.register.assert_called_once_with("fish.jpg", "fusion", pressure, True)

    def test_text_followup_reuses_context_without_registering(self):
        state = {"active_upload": {"upload_id": "b" * 32}}
        text, selected, result = prepare_message(
            {"text": "\u7ee7\u7eed\u89e3\u91ca\u521a\u624d\u7684\u7ed3\u679c", "files": []},
            None,
            state,
            self.service,
        )
        self.assertEqual(text, "\u7ee7\u7eed\u89e3\u91ca\u521a\u624d\u7684\u7ed3\u679c")
        self.assertIs(result, state)
        self.register.assert_not_called()

    def test_photo_without_text_gets_a_default_analysis_request(self):
        text, _, _ = prepare_message({"text": "", "files": ["fish.png"]}, None, None, self.service)
        self.assertIn("Predict the aquaculture system", text)

    def test_invalid_attachment_combinations_do_not_register(self):
        for files in [
            ["a.png", "b.png"],
            ["fish.csv"],
            ["fish.png", "a.json", "b.csv"],
            ["fish.png", "file.exe"],
        ]:
            with self.subTest(files=files), self.assertRaises(ValueError):
                prepare_message({"text": "\u8bc6\u522b", "files": files}, None, None, self.service)
        self.register.assert_not_called()

    def test_two_photos_do_not_trigger_fusion(self):
        with self.assertRaisesRegex(ValueError, "Two photos"):
            prepare_message({"text": "", "files": ["a.png", "b.jpg"]}, None, None, self.service)
        self.register.assert_not_called()

    def test_ocr_upload_waits_for_explicit_confirmation(self):
        self.register.return_value = {
            "upload_id": "a" * 32,
            "inference_mode": "fusion",
            "pressure_review_required": True,
        }
        text, _, state = prepare_message(
            {"text": "Analyze this fish", "files": ["fish.jpg", "fish.pdf"]},
            None,
            None,
            self.service,
        )
        self.assertEqual(state["pressure_review_pending"], "a" * 32)
        _, _, state = prepare_message("not confirmed", None, state, self.service)
        self.assertIn("pressure_review_pending", state)
        confirm = Mock(return_value={"upload_id": "a" * 32, "pressure_review_confirmed": True})
        self.service.uploads.confirm_pressure = confirm
        text, _, state = prepare_message("confirm pressure", None, state, self.service)
        confirm.assert_called_once_with("a" * 32)
        self.assertNotIn("pressure_review_pending", state)
        self.assertIn("Analyze this fish", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
