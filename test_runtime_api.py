import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import requests
import settings
import app
from deepseek_client import DeepSeekClient
from test_project import MockAdapter, completion


class HeaderAdapter(MockAdapter):
    def __init__(self, responder):
        super().__init__(responder)
        self.authorizations = []

    def send(self, request, **kwargs):
        self.authorizations.append(request.headers.get("Authorization"))
        return super().send(request, **kwargs)


class RuntimeApiTests(unittest.TestCase):
    def make_client(
        self,
        key="session-key-a",
        base="https://provider-a.example/v1",
        model="model-a",
        responder=None,
    ):
        session = requests.Session()
        session.trust_env = False
        adapter = HeaderAdapter(
            responder or (lambda *_: (200, completion({"role": "assistant", "content": "OK"})))
        )
        session.mount("https://", adapter)
        client = DeepSeekClient({}, session=session, base_url=base, api_key=key, model=model)
        self.addCleanup(client.close)
        return client, adapter

    def test_each_connection_uses_its_own_credentials_and_endpoint(self):
        a, aa = self.make_client()
        b, bb = self.make_client("session-key-b", "https://provider-b.example/api", "model-b")
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "host-key-must-not-be-used"}):
            a.check_connection()
            b.check_connection()
            a.chat([{"role": "user", "content": "Hello"}])
        self.assertEqual(aa.authorizations, ["Bearer session-key-a", "Bearer session-key-a"])
        self.assertEqual(bb.authorizations, ["Bearer session-key-b"])
        self.assertEqual(aa.seen[0]["path"], "/v1/chat/completions")
        self.assertEqual(bb.seen[0]["path"], "/api/chat/completions")
        self.assertEqual(aa.seen[0]["data"]["model"], "model-a")
        self.assertNotIn("thinking", aa.seen[0]["data"])
        self.assertNotIn("host-key-must-not-be-used", json.dumps(aa.seen))

    def test_connection_probe_is_small_and_accepts_tool_schema(self):
        client, adapter = self.make_client()
        client.check_connection()
        self.assertTrue(client.connected)
        self.assertEqual(adapter.seen[0]["method"], "POST")
        self.assertEqual(adapter.seen[0]["data"]["max_tokens"], 64)
        self.assertIn("tools", adapter.seen[0]["data"])
        self.assertFalse(adapter.seen[0]["data"]["stream"])

    def test_full_completion_endpoint_is_normalized(self):
        client, adapter = self.make_client(base="https://provider.example/v1/chat/completions/")
        client.check_connection()
        self.assertEqual(adapter.seen[0]["path"], "/v1/chat/completions")

    def test_blank_manual_values_never_fall_back_to_environment(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "host-secret"}):
            for args in [
                dict(base_url="", api_key="x", model="m"),
                dict(base_url="https://p.example", api_key="", model="m"),
                dict(base_url="https://p.example", api_key="x", model=""),
            ]:
                with self.subTest(args=args), self.assertRaises(ValueError):
                    DeepSeekClient({}, **args)

    def test_manual_key_is_not_a_request_body_field(self):
        client, adapter = self.make_client()
        client.check_connection()
        self.assertNotIn("session-key-a", json.dumps(adapter.seen[0]["data"]))

    def test_close_clears_key_and_does_not_use_host_key(self):
        client, adapter = self.make_client()
        client.close()
        with (
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": "host-secret"}),
            self.assertRaises(RuntimeError),
        ):
            client.chat([{"role": "user", "content": "Hello"}])
        self.assertFalse(client.connected)
        self.assertEqual(client._api_key, "")
        self.assertEqual(adapter.seen, [])

    def test_api_error_does_not_echo_server_body_or_secret(self):
        client, adapter = self.make_client(
            responder=lambda *_: (401, {"error": "secret echoed by server: session-key-a"})
        )
        with self.assertRaises(RuntimeError) as caught:
            client.check_connection()
        self.assertIn("401", str(caught.exception))
        self.assertNotIn("session-key-a", str(caught.exception))
        self.assertFalse(client.connected)

    def test_ui_connection_returns_server_state_and_clears_password_box(self):
        client, adapter = self.make_client()
        with (
            patch.object(app, "services", return_value=({}, None, None)),
            patch.object(app, "DeepSeekClient", return_value=client),
        ):
            result = app.connect_api(
                "https://provider-a.example/v1", "session-key-a", "model-a", None
            )
        self.assertIs(result[0], client)
        self.assertEqual(result[1]["value"], "")
        self.assertFalse(result[2]["visible"])
        self.assertTrue(result[3]["visible"])
        self.assertNotIn("session-key-a", json.dumps(result[1:]))

    def test_ui_reconnect_failure_clears_previous_connection(self):
        old, _ = self.make_client()
        bad, _ = self.make_client(responder=lambda *_: (401, {"error": "private-body"}))
        with (
            patch.object(app, "services", return_value=({}, None, None)),
            patch.object(app, "DeepSeekClient", return_value=bad),
        ):
            result = app.connect_api("https://p.example", "new-key", "new-model", old)
        self.assertIsNone(result[0])
        self.assertEqual(old._api_key, "")
        self.assertEqual(bad._api_key, "")
        self.assertTrue(result[2]["visible"])
        self.assertFalse(result[3]["visible"])
        self.assertNotIn("private-body", str(result))
        self.assertNotIn("new-key", str(result))

    def test_submission_without_connection_does_not_register_uploads_or_call_model(self):
        with patch.object(app, "services") as services:
            with self.assertRaises(Exception):
                list(app.submit_message({"files": ["fish.png"]}, None, None, None))
            services.assert_not_called()

    def test_ui_configuration_does_not_load_dotenv(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(settings, "BASE", Path(temp)):
            Path(temp, "config.json").write_text(
                json.dumps({"project_root": temp, "output_dir": "runs"})
            )
            Path(temp, ".env").write_text("DEEPSEEK_API_KEY=host-key")
            with patch.object(settings, "load_api_key_file") as loader:
                settings.load_config(load_credentials=False)
                loader.assert_not_called()

    def test_disconnect_only_clears_its_own_connection(self):
        a, _ = self.make_client()
        b, _ = self.make_client()
        a.connected = b.connected = True
        result = app.disconnect_api(a)
        self.assertIsNone(result[0])
        self.assertFalse(a.connected)
        self.assertTrue(b.connected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
