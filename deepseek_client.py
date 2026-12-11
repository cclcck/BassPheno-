import os
import json
from urllib.parse import urlparse

import requests


class DeepSeekClient:
    def __init__(self, cfg, session=None, *, base_url=None, api_key=None, model=None):
        self.manual = any(value is not None for value in (base_url, api_key, model))
        if self.manual and any(
            not isinstance(value, str) or not value.strip() for value in (base_url, api_key, model)
        ):
            raise ValueError("Enter the API base URL, API key, and model name.")
        base = base_url if self.manual else cfg.get("deepseek_base_url", "https://api.deepseek.com")
        self.base = self.normalize_base(base)
        self.model = (model if self.manual else cfg.get("deepseek_model", "deepseek-flash")).strip()
        self._api_key = api_key.strip() if self.manual else None
        if self.manual and any(ord(c) < 33 or ord(c) > 126 for c in self._api_key):
            raise ValueError(
                "The API key contains invalid characters. Paste the key without spaces or line breaks."
            )
        self.connected = False
        self.key_env = cfg.get("deepseek_api_key_env", "DEEPSEEK_API_KEY")
        self.timeout = int(cfg.get("deepseek_timeout_seconds", 120))
        self.max_tokens = int(cfg.get("deepseek_max_tokens", 1800))
        if not 1 <= self.max_tokens <= 393216:
            raise ValueError("deepseek_max_tokens is outside the allowed API range.")
        self.session = session or requests.Session()

    @staticmethod
    def normalize_base(base):
        message = (
            "Enter a valid HTTPS API base URL without credentials, query parameters, or fragments."
        )
        if not isinstance(base, str) or any(c.isspace() or ord(c) < 32 for c in base):
            raise ValueError(message)
        base = base.strip().rstrip("/")
        if base.endswith("/chat/completions"):
            base = base[: -len("/chat/completions")].rstrip("/")
        try:
            parsed = urlparse(base)
            valid = (
                parsed.scheme == "https"
                and parsed.hostname
                and parsed.port != 0
                and "@" not in parsed.netloc
                and not (parsed.query or parsed.fragment)
                and "\\" not in base
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValueError(message)
        return base

    def close(self):
        self.connected = False
        self._api_key = ""
        self.session.close()

    def check_connection(self):
        """Small generation request; some compatible services do not expose GET /models."""
        payload = self._payload(
            [{"role": "user", "content": "Reply with OK. Do not call any tools."}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "connection_probe",
                        "description": "Connection test only. Do not call.",
                        "parameters": {
                            "type": "object",
                            "properties": {},
                            "additionalProperties": False,
                        },
                    },
                }
            ],
        )
        payload["max_tokens"] = min(self.max_tokens, 64)
        data = self._request("POST", "/chat/completions", json=payload)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise RuntimeError("The API did not return a Chat Completions response.")
        reply = self._normalize(choices[0].get("message"), choices[0].get("finish_reason"))
        if not reply.get("content") and not reply.get("tool_calls"):
            raise RuntimeError("The API returned an empty connection-test response.")
        self.connected = True

    def _open_response(self, method, path, **kwargs):
        key = self._api_key if self.manual else os.environ.get(self.key_env, "").strip()
        if not key:
            if self.manual:
                raise RuntimeError("Connect with your API key before starting a conversation.")
            raise RuntimeError(
                f"Missing {self.key_env}. Set the API key in the project .env file or PyCharm environment variables, then restart the app. Standalone model analysis is still available."
            )
        try:
            response = self.session.request(
                method,
                self.base + path,
                headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                timeout=(10, self.timeout),
                allow_redirects=False,
                **kwargs,
            )
        except requests.Timeout:
            raise RuntimeError("The API request timed out. Please try again.") from None
        except requests.RequestException:
            raise RuntimeError(
                "Cannot connect to the assistant service. Check your network and proxy settings."
            ) from None
        if response.status_code != 200:
            hints = {
                400: "Invalid request format or model name. Check the configuration.",
                401: "API key authentication failed. Check your API key.",
                402: "The API account has insufficient balance.",
                404: "Endpoint or model not found. Check the model name and service URL.",
                422: "Invalid API parameters.",
                429: "API rate limit reached. Please try again later.",
                500: "Assistant service error. Please try again later.",
                503: "Assistant service is busy. Please try again later.",
            }
            # Avoid exposing credentials in HTTP error details.
            response.close()
            raise RuntimeError(
                f"API HTTP {response.status_code}: "
                + hints.get(response.status_code, "Request failed. Check the API service status.")
            )
        return response

    def _request(self, method, path, **kwargs):
        response = self._open_response(method, path, **kwargs)
        try:
            data = response.json()
        except ValueError:
            raise RuntimeError("The API did not return valid JSON.") from None
        finally:
            response.close()
        if not isinstance(data, dict) or data.get("error"):
            raise RuntimeError("The assistant service returned an API error.")
        return data

    def health(self):
        try:
            data = self._request("GET", "/models")
            names = [
                item["id"]
                for item in data.get("data", [])
                if isinstance(item, dict) and isinstance(item.get("id"), str)
            ]
            return {
                "connected": True,
                "provider": "DeepSeek API",
                "configured_model": self.model,
                "available_models": names,
                "configured_model_available": self.model in names,
                "hint": "Model list retrieved successfully; text generation has not been tested.",
            }
        except RuntimeError as exc:
            return {
                "connected": False,
                "provider": "DeepSeek API",
                "configured_model": self.model,
                "error": str(exc),
            }

    def _payload(self, messages, tools=None, stream=False):
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        if urlparse(self.base).hostname == "api.deepseek.com":
            payload["thinking"] = {"type": "disabled"}
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        return payload

    def chat(self, messages, tools=None):
        data = self._request("POST", "/chat/completions", json=self._payload(messages, tools))
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise RuntimeError("The API response has no choices.")
        choice = choices[0]
        return self._normalize(choice.get("message"), choice.get("finish_reason"))

    def _normalize(self, message, finish_reason):
        if finish_reason in ("length", "content_filter", "insufficient_system_resource"):
            raise RuntimeError(
                "The response is incomplete. Ask a more specific question or adjust the output length."
            )
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise RuntimeError("The API response has no valid assistant message.")
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise RuntimeError("The assistant returned an unsupported response format.")
        result = {"role": "assistant", "content": content}
        calls = message.get("tool_calls") or []
        if not isinstance(calls, list) or len(calls) > 5:
            raise RuntimeError("Invalid tool-call count or format.")
        ids = set()
        normalized = []
        for call in calls:
            if not isinstance(call, dict):
                raise RuntimeError("Invalid tool-call format.")
            call_id, function = call.get("id"), call.get("function")
            if (
                not isinstance(call_id, str)
                or not call_id
                or call_id in ids
                or call.get("type") != "function"
                or not isinstance(function, dict)
                or not isinstance(function.get("name"), str)
                or not isinstance(function.get("arguments"), str)
            ):
                raise RuntimeError("The tool call is missing a unique ID or JSON arguments.")
            ids.add(call_id)
            normalized.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": function["name"], "arguments": function["arguments"]},
                }
            )
        if normalized:
            result["tool_calls"] = normalized
        return result

    def stream_chat(self, messages, tools=None):
        response = self._open_response(
            "POST",
            "/chat/completions",
            json=self._payload(messages, tools, stream=True),
            stream=True,
        )
        response.encoding = "utf-8"
        text, calls, finish_reason = "", {}, None
        try:
            for line in response.iter_lines(decode_unicode=True):
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                try:
                    chunk = json.loads(raw)
                except ValueError:
                    raise RuntimeError("The streaming response contains invalid JSON.") from None
                if not isinstance(chunk, dict) or chunk.get("error"):
                    raise RuntimeError("The streaming API returned an error.")
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if content:
                    if not isinstance(content, str):
                        raise RuntimeError("Invalid streaming text format.")
                    text += content
                    yield {"type": "text", "text": content}
                for piece in delta.get("tool_calls") or []:
                    index = piece.get("index")
                    if not isinstance(index, int) or not 0 <= index < 5:
                        raise RuntimeError("The streaming tool index is out of range.")
                    call = calls.setdefault(
                        index,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if piece.get("id"):
                        call["id"] += piece["id"]
                    if piece.get("type"):
                        call["type"] = piece["type"]
                    function = piece.get("function") or {}
                    call["function"]["name"] += function.get("name") or ""
                    call["function"]["arguments"] += function.get("arguments") or ""
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
            if finish_reason is None:
                raise RuntimeError("The stream ended before a complete response was received.")
            message = {"role": "assistant", "content": text or None}
            if calls:
                message["tool_calls"] = [calls[index] for index in sorted(calls)]
            yield {"type": "message", "message": self._normalize(message, finish_reason)}
        except requests.RequestException:
            raise RuntimeError(
                "The streaming connection was interrupted. Please try again."
            ) from None
        finally:
            response.close()
