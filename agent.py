import json
import re
import uuid

from cloud_evidence import analysis_summary, tool_summary
from deepseek_client import DeepSeekClient

SYSTEM = """You are a research assistant for fish aquaculture classification. Respond in English by default, including progress updates and summaries. Use the requested language if the user specifies one. For bilingual English and Chinese responses, give the Chinese and English versions in that order with matching content. Use the full class names supplied by the tools. Describe your work without naming the underlying API provider.

Decide whether a tool is needed. For methods questions and general discussion, answer directly when the available evidence is sufficient. If analysis is requested and there is no sample ID or active upload in the conversation, ask for the missing input. Before calling a tool, briefly state what you will do. Keep internal reasoning private and summarize results in natural language. Use computed evidence for sample predictions, class probabilities, and attributions. Report tool failures accurately and distinguish program-generated reports from your own explanations. Give the result first, explain the relevant numbers, and offer a useful follow-up when appropriate.

To analyze the active upload, call analyze_upload using the exact upload_id from the context. The attachment types determine and lock the inference mode. Identify the model using model_label and inference_mode. ConvNeXt-Tiny processes image-only uploads and returns no fusion probabilities or pressure attributions. BassVP-Net (ConvNeXt-Tiny + PointNet with MLP concatenation) processes paired uploads and is the default for paired dataset samples. New uploads have unknown reference labels. Discuss prediction correctness or error correction only when true_class and outcome_group support it. For a dataset specimen, call analyze_sample with the ID from the conversation. Use dataset_split and the saved model identity when discussing dataset or historical results. Training and validation results should be identified as such.

The inputs are a 224 x 224 RGB image, 25 x 11 pointwise force features, and four overall force features. The interface maps Grad-CAM to the original image dimensions; the model's spatial resolution is unchanged. Raw images, heatmap pixels, and force arrays are local. Describe the computed numerical evidence and available visualizations, without inferring anatomical hotspot locations or physiological and meat-quality causes.

Probabilities are uncalibrated softmax outputs. Modality contributions are Shapley attributions to a target-minus-rival logit margin. reference_margin is the margin with both embeddings set to zero. Pressure integrated gradients explain the change from the training-mean force input, with visual features held fixed. A zero standardized pressure embedding is an inference reference. If completeness_ok is false, report that the integration missed its tolerance.
"""


def spec(name, description, properties, required=()):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(required),
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    spec(
        "analyze_upload",
        "Analyze the active upload using the inference mode determined by its attachments.",
        {
            "upload_id": {
                "type": "string",
                "description": "The upload_id from active_upload in the current context.",
            }
        },
        ["upload_id"],
    ),
    spec(
        "analyze_sample",
        "Analyze a paired dataset specimen and save predictions, Grad-CAM, and fingerpad force attributions.",
        {"sample_id": {"type": "string", "description": "Dataset sample ID, for example 3-51."}},
        ["sample_id"],
    ),
    spec(
        "read_analysis",
        "Read a saved analysis for a follow-up question.",
        {"record_id": {"type": "string"}},
        ["record_id"],
    ),
    spec(
        "list_samples",
        "List paired samples, optionally filtered by reference class ID (1 to 6).",
        {
            "class_id": {"type": "integer", "minimum": 1, "maximum": 6},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50},
        },
    ),
    spec(
        "recent_records",
        "List recent local analyses.",
        {"limit": {"type": "integer", "minimum": 1, "maximum": 30}},
    ),
    spec("project_info", "Get model inputs, class labels, and interpretation limits.", {}),
]


def new_session():
    return {
        "session_id": uuid.uuid4().hex,
        "memory": [],
        "last_record_id": None,
        "analysis_records": [],
        "display": [],
    }


class FishAgent:
    def __init__(self, service, cfg, client=None):
        self.service, self.cfg = service, cfg
        self.client = client or DeepSeekClient(cfg)

    def execute(self, name, args):
        if not isinstance(args, dict):
            raise ValueError("Tool arguments must be a JSON object.")
        allowed = {item["function"]["name"]: item["function"]["parameters"] for item in TOOLS}
        if name not in allowed:
            raise ValueError("Unknown tool.")
        schema = allowed[name]
        if set(args) - set(schema["properties"]) or set(schema["required"]) - set(args):
            raise ValueError("Tool arguments do not match the schema.")
        for key, value in args.items():
            prop = schema["properties"][key]
            if prop["type"] == "string" and not isinstance(value, str):
                raise ValueError("The parameter must be a string.")
            if prop["type"] == "integer" and (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not prop.get("minimum", value) <= value <= prop.get("maximum", value)
            ):
                raise ValueError("Integer parameter is outside the allowed range.")
        if name == "analyze_sample":
            return self.service.analyze(**args)
        if name == "analyze_upload":
            return self.service.uploads.analyze(**args)
        if name == "read_analysis":
            return self.service.storage.get(**args)
        if name == "list_samples":
            return self.service.dataset.list_samples(**args)
        if name == "recent_records":
            return self.service.storage.recent(**args)
        return self.service.info()

    def events(self, question, selected_sample=None, session=None):
        session = session or new_session()
        trace, status, known_samples = [], "ok", set()
        records = list(session.get("analysis_records", []))
        if session.get("last_record_id") and session["last_record_id"] not in records:
            records.append(session["last_record_id"])
        evidence = []
        for record_id in records[-3:]:
            try:
                result = self.service.storage.get(record_id)
                evidence.append(analysis_summary(result))
                known_samples.add(result["sample_id"])
            except ValueError:
                pass
        context = {
            "selected_sample_id": selected_sample,
            "available_evidence": evidence,
            "active_upload": session.get("active_upload"),
        }
        messages = [
            {
                "role": "system",
                "content": SYSTEM
                + "\nCurrent interface context and computed evidence: "
                + json.dumps(context, ensure_ascii=False, allow_nan=False),
            }
        ]
        messages.extend(session.get("memory", [])[-6:])
        messages.append({"role": "user", "content": question})
        ids = set(re.findall(r"(?<!\d)[1-6]-\d+(?!\d)", question))
        analytical = bool(
            re.search(
                r"\b(analy[sz]e|predict|prediction|classify|compare|heat\s?map|grad[- ]?cam|attribution)\b",
                question,
                re.I,
            )
        ) or any(
            word in question
            for word in (
                "\u5206\u6790",
                "\u9884\u6d4b",
                "\u5224\u65ad",
                "\u70ed\u529b",
                "\u6d4b\u70b9",
                "\u8d21\u732e",
                "\u6bd4\u8f83",
                "\u7ea0\u9519",
            )
        )
        upload_requested = bool(session.get("active_upload")) and any(
            word in question.lower() for word in ("\u4e0a\u4f20", "upload")
        )
        required = (
            {"upload-" + session["active_upload"]["upload_id"]}
            if upload_requested
            else ids
            if analytical or re.fullmatch(r"\s*[1-6]-\d+\s*", question)
            else set()
        )
        tool_failed = False
        try:
            for round_index in range(int(self.cfg.get("max_tool_rounds", 4))):
                yield {
                    "type": "round_start",
                    "round": round_index,
                    "label": "Understanding your request…"
                    if round_index == 0
                    else "Preparing a response based on the evidence…",
                }
                message = None
                if self.cfg.get("deepseek_stream", True) and hasattr(self.client, "stream_chat"):
                    for part in self.client.stream_chat(messages, TOOLS):
                        if part["type"] == "text":
                            yield {
                                "type": "assistant_delta",
                                "round": round_index,
                                "text": part["text"],
                            }
                        elif part["type"] == "message":
                            message = part["message"]
                else:
                    message = self.client.chat(messages, TOOLS)
                    if message.get("content"):
                        yield {
                            "type": "assistant_delta",
                            "round": round_index,
                            "text": message["content"],
                        }
                if message is None:
                    raise RuntimeError("The assistant did not return a complete message.")
                messages.append(message)
                calls = message.get("tool_calls") or []
                if not calls:
                    answer = (message.get("content") or "").strip()
                    if not answer:
                        raise RuntimeError("The assistant returned an empty response.")
                    if required - known_samples and not tool_failed:
                        messages.append(
                            {
                                "role": "user",
                                "content": "Evidence is missing for the following sample(s): "
                                + ", ".join(sorted(required - known_samples))
                                + ". First call "
                                + ("analyze_upload" if upload_requested else "analyze_sample")
                                + " to obtain computed evidence, then answer the original question.",
                            }
                        )
                        yield {
                            "type": "draft_rejected",
                            "round": round_index,
                            "label": "Verifying sample evidence…",
                        }
                        continue
                    break
                if len(calls) > 5:
                    raise ValueError("Too many tool calls in one round.")
                for call in calls:
                    function = call["function"]
                    name, args = function.get("name", ""), function.get("arguments", "{}")
                    try:
                        if isinstance(args, str):
                            args = json.loads(args)
                        if name == "analyze_upload" and (
                            not isinstance(args, dict)
                            or args.get("upload_id")
                            != session.get("active_upload", {}).get("upload_id")
                        ):
                            raise ValueError(
                                "Only analyze an image explicitly uploaded in the current conversation."
                            )
                        yield {
                            "type": "tool_start",
                            "name": name,
                            "arguments": args,
                            "call_id": call["id"],
                        }
                        result = self.execute(name, args)
                        cloud_result = tool_summary(name, result)
                        if name in ("analyze_sample", "read_analysis", "analyze_upload"):
                            session["last_record_id"] = result["record_id"]
                            if result["record_id"] not in records:
                                records.append(result["record_id"])
                            known_samples.add(result["sample_id"])
                            session["analysis_records"] = records[-30:]
                    except Exception as exc:
                        tool_failed = True
                        result = {"error": str(exc)}
                        cloud_result = {
                            "error": "The local analysis tool failed. Check the sample ID or local logs.",
                            "error_type": type(exc).__name__,
                        }
                    trace.append(
                        {
                            "tool": name,
                            "tool_call_id": call["id"],
                            "arguments": args,
                            "result": result,
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": json.dumps(
                                cloud_result, ensure_ascii=False, allow_nan=False
                            ),
                        }
                    )
                    yield {
                        "type": "tool_end",
                        "name": name,
                        "arguments": args,
                        "call_id": call["id"],
                        "result": result,
                    }
            else:
                raise RuntimeError("The tool-call limit was reached. Try a more specific question.")
        except Exception as exc:
            answer, status = str(exc), "error"
            yield {"type": "error", "text": answer}
        session.setdefault("memory", []).extend(
            [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        )
        session["memory"] = session["memory"][-6:]
        self.service.storage.chat(session["session_id"], question, answer, trace, status)
        yield {
            "type": "done",
            "answer": answer,
            "session": session,
            "trace": trace,
            "status": status,
        }

    def answer(self, question, selected_sample=None, session=None):
        for event in self.events(question, selected_sample, session):
            if event["type"] == "done":
                return event["answer"], event["session"], event["trace"]
