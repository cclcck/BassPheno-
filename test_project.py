import settings  # noqa: F401 - initialize runtime settings before numerical imports
import unittest
import tempfile
import json
import os
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlparse
import requests
import numpy as np
from settings import load_config
from analysis_service import AnalysisService
from agent import FishAgent
from deepseek_client import DeepSeekClient
from cloud_evidence import analysis_summary
from image_display import overlay_on_original, original_space_paths
from PIL import Image


class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cfg = load_config()
        cfg["output_dir"] = cls.temp.name
        cls.service = AnalysisService(cfg)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_fixed_split_matches_saved_predictions(self):
        from model_service import WEIGHT_ROOT

        data = self.service.dataset
        model = self.service.models.deployed()
        with np.load(WEIGHT_ROOT / "fixed_split_predictions.npz") as archived:
            np.testing.assert_array_equal(archived["indices"], data.plan["val"] + data.plan["test"])
            errors = []
            correct = [0, 0]
            evaluated = 0
            for j in range(len(data.plan["val"]), len(archived["indices"])):
                index = int(archived["indices"][j])
                sample = data.get(data.rows[index]["pair_id"])
                self.assertEqual(sample["dataset_split"], "test")
                state = model.forward(sample)
                pairs = (("concat_mlp", "probabilities"), ("visual", "baseline_probabilities"))
                for k, (archive_key, runtime_key) in enumerate(pairs):
                    expected = archived[archive_key][j]
                    observed = state[runtime_key]
                    self.assertEqual(int(expected.argmax()), int(observed.argmax()))
                    errors.append(float(np.max(np.abs(expected - observed))))
                    correct[k] += int(observed.argmax() == sample["true_index"])
                evaluated += 1
        self.assertEqual((evaluated, correct), (54, [48, 47]))
        self.assertLess(max(errors), 0.0005)
        print("FIXED_SPLIT_MAX_PROBABILITY_ERROR", max(errors))

    def test_explanation_and_record(self):
        r = self.service.analyze("3-51")
        self.assertIn("BassVP-Net", r["model_label"])
        c = r["modality_contributions"]
        self.assertAlmostEqual(
            c["total_margin"],
            c["visual_margin"] + c["pressure_margin"] + c["reference_margin"],
            places=4,
        )
        self.assertTrue(r["pressure_attribution"]["completeness_ok"])
        a = np.load(r["files"]["gradcam_array"])
        self.assertEqual(a.shape, (7, 7))
        self.assertTrue(np.isfinite(a).all())
        self.assertGreaterEqual(float(a.min()), 0)
        self.assertLessEqual(float(a.max()), 1.000001)
        with np.load(r["files"]["pressure_arrays"]) as arrays:
            self.assertLess(
                float(np.max(np.abs(arrays["point_channel"][[1, 3, 21, 23, 24]]))), 1e-8
            )
        self.assertEqual(self.service.storage.get(r["record_id"])["sample_id"], "3-51")
        self.assertTrue(all(Path(p).exists() for p in r["files"].values()))
        sample = self.service.dataset.get("3-51")
        with (
            Image.open(sample["image_path"]) as source,
            Image.open(r["files"]["original"]) as original,
            Image.open(r["files"]["gradcam"]) as overlay,
        ):
            self.assertEqual(overlay.size, source.size)
            self.assertEqual(original.size, source.size)
            self.assertTrue(np.array_equal(np.asarray(original), np.asarray(source.convert("RGB"))))
            self.assertEqual(r["gradcam"]["display_size_wh"], list(source.size))
        for key in ("input_224", "gradcam_224"):
            with Image.open(r["files"][key]) as image:
                self.assertEqual(image.size, (224, 224))
        self.assertEqual(r["gradcam"]["model_input_size_wh"], [224, 224])

    def test_model_runs_after_deepseek_tool_request(self):
        service = self.service
        with service.storage.connection() as con:
            before = con.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]

        class ToolClient:
            calls = 0

            def chat(self, messages, tools):
                self.calls += 1
                self.messages = messages
                if self.calls == 1:
                    with service.storage.connection() as con:
                        assert con.execute("SELECT COUNT(*) FROM analyses").fetchone()[0] == before
                    return {
                        "role": "assistant",
                        "content": "\u6211\u4f1a\u5148\u5206\u6790\u6837\u672c\uff0c\u518d\u6bd4\u8f83\u4e24\u79cd\u8f93\u5165\u7684\u4f5c\u7528\u3002",
                        "tool_calls": [
                            {
                                "id": "call_real_1",
                                "type": "function",
                                "function": {
                                    "name": "analyze_sample",
                                    "arguments": '{"sample_id":"3-51"}',
                                },
                            }
                        ],
                    }
                return {
                    "role": "assistant",
                    "content": "\u4f9d\u636e\u5df2\u8ba1\u7b97\u8bc1\u636e\uff0c\u878d\u5408\u9884\u6d4b\u4e3a\u7f51\u7bb1\u517b\u6b96\u3002",
                }

        client = ToolClient()
        agent = FishAgent(self.service, self.service.cfg, client)
        answer, session, trace = agent.answer("\u5206\u67903-51", "1-31")
        self.assertEqual(trace[0]["tool_call_id"], "call_real_1")
        self.assertEqual(trace[0]["result"]["sample_id"], "3-51")
        self.assertEqual(
            self.service.storage.get(session["last_record_id"])["prediction"]["class_id"], 3
        )
        evidence_message = next(message for message in client.messages if message["role"] == "tool")
        self.assertEqual(json.loads(evidence_message["content"])["prediction"]["class_id"], 3)


class MockAdapter(requests.adapters.BaseAdapter):
    def __init__(self, responder):
        super().__init__()
        self.responder = responder
        self.seen = []

    def send(self, request, **kwargs):
        data = json.loads(request.body) if request.body else None
        self.seen.append(
            {"path": urlparse(request.url).path, "method": request.method, "data": data}
        )
        status, body = self.responder(self.seen[-1], len(self.seen))
        response = requests.Response()
        response.status_code = status
        response._content = (
            body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)
        ).encode("utf-8")
        response._content_consumed = True
        response.headers["Content-Type"] = (
            "text/event-stream" if isinstance(body, str) else "application/json"
        )
        response.request = request
        return response

    def close(self):
        pass


def completion(message, finish_reason="stop"):
    return {"choices": [{"message": message, "finish_reason": finish_reason}]}


class ImageDisplayTests(unittest.TestCase):
    def test_overlay_preserves_aspect_and_left_right_mapping(self):
        cam = np.tile(np.linspace(0, 1, 7, dtype=np.float32), (7, 1))
        for size in ((360, 90), (90, 360)):
            with self.subTest(size=size):
                result = overlay_on_original(Image.new("RGB", size, (20, 40, 60)), cam, alpha=1)
                self.assertEqual(result.size, size)
                pixels = np.asarray(result)
                self.assertGreater(int(pixels[size[1] // 2, 0, 2]), int(pixels[size[1] // 2, 0, 0]))
                self.assertGreater(
                    int(pixels[size[1] // 2, -1, 0]), int(pixels[size[1] // 2, -1, 2])
                )

    def test_zero_alpha_preserves_original_pixels(self):
        pixels = np.random.default_rng(0).integers(0, 256, (83, 319, 3), dtype=np.uint8)
        result = overlay_on_original(
            Image.fromarray(pixels), np.ones((7, 7), dtype=np.float32), alpha=0
        )
        self.assertTrue(np.array_equal(np.asarray(result), pixels))

    def test_old_square_overlay_is_restored_without_overwriting_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            Image.new("RGB", (400, 100), (60, 90, 120)).save(folder / "original.png")
            Image.new("RGB", (224, 224), (255, 0, 255)).save(folder / "gradcam_overlay.png")
            np.save(folder / "gradcam_7x7.npy", np.eye(7, dtype=np.float32))
            files = {
                "original": str(folder / "original.png"),
                "gradcam": str(folder / "gradcam_overlay.png"),
                "gradcam_array": str(folder / "gradcam_7x7.npy"),
            }
            before = (folder / "gradcam_overlay.png").read_bytes()
            original, overlay = original_space_paths(files)
            self.assertEqual(original, files["original"])
            self.assertNotEqual(overlay, files["gradcam"])
            with Image.open(overlay) as image:
                self.assertEqual(image.size, (400, 100))
            self.assertEqual((folder / "gradcam_overlay.png").read_bytes(), before)
            self.assertEqual(original_space_paths(files), (original, overlay))

    def test_old_record_missing_cam_is_not_shown_as_square_heatmap(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            Image.new("RGB", (400, 100)).save(folder / "original.png")
            Image.new("RGB", (224, 224)).save(folder / "old.png")
            original, overlay = original_space_paths(
                {"original": str(folder / "original.png"), "gradcam": str(folder / "old.png")}
            )
            self.assertIsNotNone(original)
            self.assertIsNone(overlay)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key-not-a-real-secret"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.cfg = load_config()
        self.cfg["deepseek_stream"] = False

    def client(self, responder):
        adapter = MockAdapter(responder)
        session = requests.Session()
        session.trust_env = False
        session.mount("https://", adapter)
        self.addCleanup(session.close)
        return DeepSeekClient(self.cfg, session=session), adapter

    def test_deepseek_tool_call_ids_and_storage(self):
        def respond(request, number):
            if number == 1:
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_inputs_1",
                            "type": "function",
                            "function": {"name": "project_info", "arguments": "{}"},
                        }
                    ],
                }
            else:
                message = {
                    "role": "assistant",
                    "content": "\u6a21\u578b\u63a5\u6536\u56fe\u50cf\u548c\u914d\u5bf9\u7684\u6307\u8179\u538b\u529b\u6570\u636e\u3002",
                }
            return 200, completion(message)

        client, adapter = self.client(respond)
        from storage import Storage

        with tempfile.TemporaryDirectory() as tmp:

            class FakeService:
                storage = Storage(tmp)

                def info(self):
                    return {"inputs": ["image", "pressure"], "files": {"private": "DO_NOT_SEND"}}

            agent = FishAgent(FakeService(), self.cfg, client)
            answer, session, trace = agent.answer(
                "\u6a21\u578b\u6709\u54ea\u4e9b\u8f93\u5165\uff1f", "3-51"
            )
            self.assertIn("\u6307\u8179\u538b\u529b", answer)
            self.assertEqual(trace[0]["tool"], "project_info")
            payload = adapter.seen[1]["data"]
            last = payload["messages"][-1]
            self.assertEqual(last["role"], "tool")
            self.assertEqual(last["tool_call_id"], "call_inputs_1")
            self.assertEqual(payload["messages"][-2]["tool_calls"][0]["id"], last["tool_call_id"])
            self.assertEqual(json.loads(last["content"])["inputs"], ["image", "pressure"])
            self.assertNotIn("DO_NOT_SEND", json.dumps(payload))
            self.assertEqual(payload["thinking"], {"type": "disabled"})
            with self.assertRaises(ValueError):
                agent.execute("delete_files", {})
            with self.assertRaises(ValueError):
                agent.execute("analyze_sample", {"sample_id": "3-51", "fold": 1})
            with FakeService.storage.connection() as con:
                self.assertEqual(con.execute("SELECT COUNT(*) FROM conversations").fetchone()[0], 1)

    def test_missing_key_works_without_network(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):
            client, adapter = self.client(
                lambda *_: self.fail("\u6ca1\u6709\u5bc6\u94a5\u65f6\u4e0d\u5e94\u8054\u7f51")
            )
            self.assertFalse(client.health()["connected"])
            with self.assertRaisesRegex(RuntimeError, "DEEPSEEK_API_KEY"):
                client.chat([{"role": "user", "content": "Hello"}])
            self.assertEqual(adapter.seen, [])

    def test_missing_api_key_does_not_run_classifier(self):
        from storage import Storage

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):

            class FakeService:
                storage = Storage(tmp)

                def analyze(self, **kwargs):
                    raise AssertionError(
                        "API\u672a\u8fde\u63a5\uff0c\u4e0d\u5e94\u5148\u8fd0\u884c\u5206\u7c7b\u5668"
                    )

            client, adapter = self.client(
                lambda *_: self.fail("\u4e0d\u5e94\u53d1\u51faHTTP\u8bf7\u6c42")
            )
            events = list(FishAgent(FakeService(), self.cfg, client).events("\u5206\u67903-51"))
            self.assertEqual(events[-1]["status"], "error")
            self.assertEqual(events[-1]["trace"], [])
            self.assertIn("DEEPSEEK_API_KEY", events[-1]["answer"])
            self.assertEqual(adapter.seen, [])

    def test_key_file_loading_and_environment_priority(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(settings, "BASE", Path(tmp)):
            path = Path(tmp)
            (path / ".env").write_text(
                '\ufeff# \u672c\u673a\u5bc6\u94a5\nDEEPSEEK_API_KEY="test-file-key"\n',
                encoding="utf-8",
            )
            (path / "config.json").write_text(
                json.dumps({"project_root": tmp, "output_dir": "runs"}), encoding="utf-8"
            )
            os.environ.pop("DEEPSEEK_API_KEY", None)
            settings.load_config()
            self.assertEqual(os.environ["DEEPSEEK_API_KEY"], "test-file-key")
            os.environ["DEEPSEEK_API_KEY"] = "test-environment-key"
            settings.load_config()
            self.assertEqual(os.environ["DEEPSEEK_API_KEY"], "test-environment-key")
            os.environ["DEEPSEEK_API_KEY"] = ""
            settings.load_config()
            self.assertEqual(os.environ["DEEPSEEK_API_KEY"], "")

    def test_status_errors_do_not_echo_keys(self):
        for status in (400, 401, 402, 404, 422, 429, 500, 503, 302):
            with self.subTest(status=status):
                client, _ = self.client(
                    lambda *_, code=status: (code, {"error": "test-key-not-a-real-secret"})
                )
                with self.assertRaises(RuntimeError) as raised:
                    client.chat([{"role": "user", "content": "Hello"}])
                self.assertIn(str(status), str(raised.exception))
                self.assertNotIn("test-key-not-a-real-secret", str(raised.exception))

    def test_models_health_does_not_generate(self):
        client, adapter = self.client(lambda *_: (200, {"data": [{"id": "deepseek-flash"}]}))
        result = client.health()
        self.assertTrue(result["connected"])
        self.assertTrue(result["configured_model_available"])
        self.assertEqual([(r["method"], r["path"]) for r in adapter.seen], [("GET", "/models")])

    def test_reject_unexpected_endpoints(self):
        for base in (
            "http://api.deepseek.com",
            "ftp://example.com",
            "https://user:pass@api.deepseek.com",
            "https://api.deepseek.com?x=1",
            "https://api.deepseek.com#fragment",
            "https://api.deepseek.com:bad",
        ):
            with self.subTest(base=base):
                cfg = load_config()
                cfg["deepseek_base_url"] = base
                with self.assertRaises(ValueError):
                    DeepSeekClient(cfg)

    def test_truncated_response_is_not_presented_as_complete(self):
        client, _ = self.client(
            lambda *_: (200, completion({"role": "assistant", "content": "partial"}, "length"))
        )
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            client.chat([{"role": "user", "content": "Hello"}])

    def test_reject_tool_call_without_id(self):
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"type": "function", "function": {"name": "project_info", "arguments": "{}"}}
            ],
        }
        client, _ = self.client(lambda *_: (200, completion(message, "tool_calls")))
        with self.assertRaisesRegex(RuntimeError, "unique ID"):
            client.chat([{"role": "user", "content": "Hello"}])

    def test_english_request_is_grounded_and_files_stay_local(self):
        def respond(request, number):
            if number == 1:
                return 200, completion(
                    {
                        "role": "assistant",
                        "content": "I will analyze the selected sample.",
                        "tool_calls": [
                            {
                                "id": "call_en_1",
                                "type": "function",
                                "function": {
                                    "name": "analyze_sample",
                                    "arguments": '{"sample_id":"3-51"}',
                                },
                            }
                        ],
                    },
                    "tool_calls",
                )
            return 200, completion(
                {"role": "assistant", "content": "The fusion prediction is Cage Aquaculture."}
            )

        client, adapter = self.client(respond)
        from storage import Storage

        with tempfile.TemporaryDirectory() as tmp:

            class FakeService:
                storage = Storage(tmp)
                calls = []

                def analyze(self, sample_id):
                    self.calls.append(sample_id)
                    r = {
                        "record_id": "test-record",
                        "sample_id": sample_id,
                        "created_at": "test",
                        "prediction": {"name_en": "Cage Aquaculture"},
                        "predicted_probability": 0.7,
                        "files": {"original": "PRIVATE_LOCAL_FILE.png"},
                        "raw_pressure": "PRIVATE_RAW_ARRAY",
                        "checkpoint_sha256": {"PRIVATE_CHECKPOINT": "hash"},
                        "report": "PRIVATE_REPORT",
                    }
                    self.storage.save_analysis(r, Path(tmp))
                    return r

            service = FakeService()
            agent = FishAgent(service, self.cfg, client)
            answer, session, trace = agent.answer("Analyze the selected sample in English.", "3-51")
            self.assertEqual(service.calls, ["3-51"])
            self.assertIn("Cage Aquaculture", answer)
            payload = json.dumps(adapter.seen[1]["data"])
            for value in (
                "PRIVATE_LOCAL_FILE",
                "PRIVATE_RAW_ARRAY",
                "PRIVATE_CHECKPOINT",
                "PRIVATE_REPORT",
            ):
                self.assertNotIn(value, payload)
            self.assertIn("Cage Aquaculture", payload)
            self.assertEqual(trace[0]["tool_call_id"], "call_en_1")
            followup, new_state, new_trace = agent.answer(
                "Explain the previous result in English.", None, session
            )
            self.assertEqual(service.calls, ["3-51"])
            self.assertEqual(new_trace, [])
            self.assertIn("Cage Aquaculture", adapter.seen[2]["data"]["messages"][0]["content"])

    def test_streaming_text_and_fragmented_tool_arguments(self):
        deltas = [
            {"content": "\u6211\u4f1a\u5148\u5206\u6790\u3002"},
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_stream_1",
                        "type": "function",
                        "function": {"name": "analyze_sample", "arguments": '{"sample_'},
                    }
                ]
            },
            {
                "tool_calls": [
                    {"index": 0, "function": {"arguments": 'id":"3-51"}'}},
                    {
                        "index": 1,
                        "id": "call_stream_2",
                        "type": "function",
                        "function": {"name": "analyze_sample", "arguments": '{"sample_id":"4-24"}'},
                    },
                ]
            },
        ]
        chunks = [{"choices": [{"delta": delta, "finish_reason": None}]} for delta in deltas]
        chunks.append({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
        stream = (
            "\n\n".join("data: " + json.dumps(chunk, ensure_ascii=False) for chunk in chunks)
            + "\n\ndata: [DONE]\n\n"
        )
        client, adapter = self.client(lambda *_: (200, stream))
        events = list(client.stream_chat([{"role": "user", "content": "\u5206\u67903-51"}]))
        self.assertEqual(events[0]["text"], "\u6211\u4f1a\u5148\u5206\u6790\u3002")
        call = events[-1]["message"]["tool_calls"][0]
        self.assertEqual(call["id"], "call_stream_1")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"sample_id": "3-51"})
        self.assertEqual(events[-1]["message"]["tool_calls"][1]["id"], "call_stream_2")
        self.assertEqual(
            json.loads(events[-1]["message"]["tool_calls"][1]["function"]["arguments"]),
            {"sample_id": "4-24"},
        )
        self.assertTrue(adapter.seen[0]["data"]["stream"])

    def test_streaming_rejects_incomplete_connection(self):
        stream = (
            "data: "
            + json.dumps({"choices": [{"delta": {"content": "partial"}, "finish_reason": None}]})
            + "\n\n"
        )
        client, _ = self.client(lambda *_: (200, stream))
        with self.assertRaisesRegex(RuntimeError, "stream ended"):
            list(client.stream_chat([{"role": "user", "content": "Hello"}]))

    def test_missing_sample_is_clarified_without_running_model(self):
        client, adapter = self.client(
            lambda *_: (
                200,
                completion(
                    {
                        "role": "assistant",
                        "content": "\u8bf7\u544a\u8bc9\u6211\u9700\u8981\u5206\u6790\u7684\u6837\u672c\u7f16\u53f7\uff0c\u4f8b\u59823-51\u3002",
                    }
                ),
            )
        )
        from storage import Storage

        with tempfile.TemporaryDirectory() as tmp:

            class FakeService:
                storage = Storage(tmp)

                def analyze(self, **kwargs):
                    raise AssertionError(
                        "\u5c1a\u672a\u786e\u8ba4\u6837\u672c\uff0c\u4e0d\u5e94\u8fd0\u884c\u6a21\u578b"
                    )

            answer, session, trace = FishAgent(FakeService(), self.cfg, client).answer(
                "\u8bf7\u5e2e\u6211\u5224\u65ad\u8fd9\u6761\u9c7c\u7684\u6765\u6e90\u3002", None
            )
            self.assertIn("\u6837\u672c\u7f16\u53f7", answer)
            self.assertEqual(trace, [])
            self.assertIn(
                '"selected_sample_id": null', adapter.seen[0]["data"]["messages"][0]["content"]
            )

    def test_unsupported_prediction_is_not_accepted(self):
        client, _ = self.client(
            lambda *_: (
                200,
                completion(
                    {
                        "role": "assistant",
                        "content": "\u9884\u6d4b\u4e3a\u7f51\u7bb1\u517b\u6b96\uff0c\u6982\u738799%\u3002",
                    }
                ),
            )
        )
        from storage import Storage

        with tempfile.TemporaryDirectory() as tmp:

            class FakeService:
                storage = Storage(tmp)

            events = list(FishAgent(FakeService(), self.cfg, client).events("\u5206\u67903-51"))
            self.assertEqual(events[-1]["status"], "error")
            self.assertNotIn("99%", events[-1]["answer"])
            self.assertTrue(any(event["type"] == "draft_rejected" for event in events))

    def test_conversation_history_persists(self):
        from storage import Storage

        with tempfile.TemporaryDirectory() as tmp:
            store = Storage(tmp)
            store.chat("session-1", "\u5206\u67903-51", "\u56de\u7b54\u4e00", [])
            store.chat("session-1", "\u7ee7\u7eed\u89e3\u91ca", "\u56de\u7b54\u4e8c", [])
            self.assertEqual(store.sessions()[0]["title"], "\u5206\u67903-51")
            rows = store.conversation("session-1")
            self.assertEqual(
                [row["answer"] for row in rows], ["\u56de\u7b54\u4e00", "\u56de\u7b54\u4e8c"]
            )

    def test_prior_evidence_is_summarized(self):
        result = {
            "sample_id": "3-51",
            "predicted_probability": 0.7,
            "files": {"image": "private"},
            "pressure_attribution": {"top_points": [{"point_id": "p22"}], "raw": "private"},
        }
        summary = analysis_summary(result)
        self.assertNotIn("files", summary)
        self.assertNotIn("raw", summary["pressure_attribution"])
        self.assertTrue(summary["local_visualizations_available"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
