import settings  # noqa: F401 - initialize runtime settings before numerical imports
import argparse
import time
from functools import lru_cache
from pathlib import Path

from settings import BASE, load_config
from analysis_service import AnalysisService
from agent import FishAgent, new_session
from image_display import original_space_paths
from deepseek_client import DeepSeekClient
from uploads import PRESSURE_EXTENSIONS


WELCOME_HTML = """
<div class="welcome-heading">
    <div class="welcome-mark" aria-hidden="true">{icon}</div>
    <h1>What would you like to explore?</h1>
    <p>Upload a fish photo or ask about a sample.<br>I can help you interpret the results and the evidence behind them.</p>
</div>
"""


TOOL_LABELS = {
    "analyze_sample": "Analyze sample",
    "read_analysis": "Read saved analysis",
    "analyze_upload": "Analyze uploaded image",
    "list_samples": "Find paired samples",
    "recent_records": "Find analysis records",
    "project_info": "Read research methods",
}


def brand_icon():
    return (BASE / "assets/fish_phenotype.svg").read_text(encoding="utf-8")


def model_label(result):
    if result.get("model_label"):
        return result["model_label"]
    if result.get("fold") is not None:
        return (
            "Vision-only model · DenseNet121"
            if result.get("inference_mode") == "vision"
            else "DenseNet121 + PointNet (linear concatenation)"
        )
    return (
        "Fusion model · Vision + fingerpad pressure"
        if result.get("inference_mode") == "fusion"
        else "Vision-only model · ConvNeXt-Tiny"
    )


@lru_cache(maxsize=1)
def services():
    cfg = load_config(load_credentials=False)
    service = AnalysisService(cfg)
    return cfg, service, None


def close_connection(connection):
    if connection is not None:
        connection.close()


def require_connection(connection):
    if connection is None or not connection.connected:
        import gradio as gr

        raise gr.Error("Connect your API first using the connection form.")


def connect_api(base_url, api_key, model, previous):
    import gradio as gr

    close_connection(previous)
    client = None
    try:
        client = DeepSeekClient(services()[0], base_url=base_url, api_key=api_key, model=model)
        client.check_connection()
    except (ValueError, RuntimeError) as exc:
        if client is not None:
            client.close()

        error = str(exc)
        return (
            None,
            gr.update(value=""),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            "Not connected",
            gr.update(interactive=False),
            "Connection failed: " + error,
        )
    return (
        client,
        gr.update(value=""),
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(visible=True),
        "Connected · " + client.model,
        gr.update(interactive=True),
        "",
    )


def disconnect_api(connection):
    import gradio as gr

    close_connection(connection)
    return (
        None,
        gr.update(value=""),
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(visible=False),
        "Not connected · Enter your API details to begin.",
        gr.update(interactive=False),
        "",
    )


def history_choices():
    return [
        (item["title"] or "Untitled conversation", item["session_id"])
        for item in services()[1].storage.sessions()
    ]


def result_messages(result):
    import gradio as gr

    files = result.get("files", {})
    display_name = result.get("image_name", result["sample_id"])
    original, overlay = original_space_paths(files)
    items = [
        (path, label)
        for path, label in ((original, "Original image"), (overlay, "Grad-CAM overlay"))
        if path
    ]
    messages = []
    if result.get("model_label"):
        messages.append(
            {
                "role": "assistant",
                "content": "**Model used: "
                + model_label(result)
                + "**\n\nNew uploaded image; the true class is unknown.",
            }
        )
    if items:
        messages.append(
            {
                "role": "assistant",
                "content": gr.Gallery(
                    value=items,
                    columns=2,
                    height=220,
                    object_fit="contain",
                    label=f"{display_name} · Original image and Grad-CAM (original aspect ratio)",
                    show_label=True,
                    interactive=False,
                    allow_preview=True,
                    format="png",
                    render=False,
                ),
            }
        )
    if original and not overlay:
        messages.append(
            {
                "role": "assistant",
                "content": "This record has no Grad-CAM data at the original aspect ratio. Please analyze the sample again.",
            }
        )
    if files.get("pressure_plot") and Path(files["pressure_plot"]).is_file():
        messages.append(
            {
                "role": "assistant",
                "content": gr.Image(
                    value=files["pressure_plot"],
                    label="Fingerpad pressure attribution",
                    interactive=False,
                    height=310,
                    render=False,
                ),
                "metadata": {"title": "View fingerpad pressure attribution", "status": "done"},
            }
        )
    if files.get("original"):
        folder = Path(files["original"]).parent
        downloadable = [
            str(folder / name)
            for name in (
                "original.png",
                "result.json",
                "pressure_points.csv",
                "pressure_importance.svg",
                "modality_contributions.svg",
                "pressure_import.csv",
            )
            if (folder / name).is_file()
        ]
        if overlay:
            downloadable.insert(1, overlay)
        if downloadable:
            messages.append(
                {
                    "role": "assistant",
                    "content": gr.File(
                        value=downloadable,
                        label=f"Sample {result['sample_id']} · Download evidence and vector plots",
                        interactive=False,
                        render=False,
                    ),
                    "metadata": {"title": "Download analysis files", "status": "done"},
                }
            )
    return messages


def tool_card(event, done=False):
    name, args = event["name"], event.get("arguments") or {}
    sample = args.get("sample_id", "") if isinstance(args, dict) else ""
    title = TOOL_LABELS.get(name, name) + (f" · {sample}" if sample else "")
    result = event.get("result", {})
    if not done:
        content = "Running the analysis tool. Please wait."
    elif isinstance(result, dict) and result.get("error"):
        content = "Tool could not complete: " + result["error"]
        title += " · Incomplete"
    elif name in ("analyze_sample", "read_analysis", "analyze_upload"):
        content = (
            "Model used: " + model_label(result) + ". " if result.get("model_label") else ""
        ) + "Prediction probabilities and attribution evidence are ready. Preparing an explanation."
    else:
        content = "The relevant information is ready. Preparing a response based on these findings."
    return {
        "role": "assistant",
        "content": content,
        "metadata": {"title": title, "status": "done" if done else "pending"},
    }


def respond(question, selected_sample, session, connection=None):
    import gradio as gr

    require_connection(connection)
    session = session or new_session()
    question = (question or "").strip()
    if not question:
        return
    session.setdefault("display", []).append({"role": "user", "content": question})
    display = session["display"]
    round_slots, tool_slots = {}, {}
    phase = "Connecting to the assistant…"
    last_paint = 0.0

    def frame(busy=True):
        return (
            session,
            gr.update(value=display, visible=True),
            gr.update(visible=False),
            gr.update(value={"text": "", "files": []}, interactive=not busy),
            phase,
            gr.update(interactive=not busy),
            gr.update(interactive=not busy),
            gr.update(choices=history_choices(), value=session["session_id"], interactive=True)
            if not busy
            else gr.update(interactive=False),
        )

    yield frame()
    cfg, service, _ = services()
    agent = FishAgent(service, cfg, connection)
    for event in agent.events(question, selected_sample, session):
        kind = event["type"]
        if kind == "round_start":
            phase = event["label"]
        elif kind == "assistant_delta":
            slot = round_slots.get(event["round"])
            if slot is None:
                slot = len(display)
                round_slots[event["round"]] = slot
                display.append({"role": "assistant", "content": ""})
            display[slot]["content"] += event["text"]
            phase = "Writing a response…"
        elif kind == "draft_rejected":
            slot = round_slots.get(event["round"])
            if slot is not None:
                display[slot] = {
                    "role": "assistant",
                    "content": "Computing additional evidence for the current sample.",
                    "metadata": {"title": "Verify evidence", "status": "done"},
                }
            phase = event["label"]
        elif kind == "tool_start":
            tool_slots[event["call_id"]] = len(display)
            display.append(tool_card(event))
            phase = TOOL_LABELS.get(event["name"], "Running analysis tool") + "…"
        elif kind == "tool_end":
            card = tool_card(event, done=True)
            slot = tool_slots.get(event["call_id"])
            if slot is not None:
                display[slot] = card
            else:
                display.append(card)
            if event["name"] in ("analyze_sample", "read_analysis", "analyze_upload") and not event[
                "result"
            ].get("error"):
                display.extend(result_messages(event["result"]))
            phase = "Evidence is ready. Preparing an explanation…"
        elif kind == "error":
            display.append(
                {"role": "assistant", "content": "**Request incomplete**\n\n" + event["text"]}
            )
            phase = "Connection or analysis failed. Please check your input and try again."
        elif kind == "done":
            session = event["session"]
            session["display"] = display
            phase = (
                "Response complete · Ask a follow-up question"
                if event["status"] == "ok"
                else "Request incomplete"
            )
            yield frame(busy=False)
            return
        if kind == "assistant_delta" and time.monotonic() - last_paint < 0.06:
            continue
        last_paint = time.monotonic()
        yield frame()


def reset_chat():
    import gradio as gr

    return (
        new_session(),
        gr.update(value=[], visible=False),
        gr.update(visible=True),
        gr.update(value={"text": "", "files": []}, interactive=True),
        "Enter to send · Shift + Enter for a new line",
        gr.update(interactive=True),
        gr.update(interactive=True),
        gr.update(choices=history_choices(), value=None, interactive=True),
    )


def restore_chat(session_id):
    import gradio as gr

    if not session_id:
        return reset_chat()
    service = services()[1]
    rows = service.storage.conversation(session_id)
    session = new_session()
    session["session_id"] = session_id
    for row in rows:
        session["display"].append({"role": "user", "content": row["question"]})
        for item in row["trace"]:
            if item.get("tool") not in ("analyze_sample", "read_analysis", "analyze_upload"):
                continue
            result = item.get("result", {})
            if not result.get("record_id"):
                continue
            session["last_record_id"] = result["record_id"]
            if result.get("upload_id"):
                try:
                    session["active_upload"] = service.uploads.get(result["upload_id"])
                except ValueError:
                    pass
            if result["record_id"] not in session["analysis_records"]:
                session["analysis_records"].append(result["record_id"])
            session["display"].extend(result_messages(result))
        session["display"].append({"role": "assistant", "content": row["answer"]})
        session["memory"].extend(
            [
                {"role": "user", "content": row["question"]},
                {"role": "assistant", "content": row["answer"]},
            ]
        )
    session["memory"] = session["memory"][-6:]
    return (
        session,
        gr.update(value=session["display"], visible=bool(rows)),
        gr.update(visible=not rows),
        gr.update(value={"text": "", "files": []}, interactive=True),
        "Conversation restored · Ask a follow-up question",
        gr.update(interactive=True),
        gr.update(interactive=True),
        gr.update(choices=history_choices(), value=session_id, interactive=True),
    )


def respond_upload(photo, mode, pressure, confirmed, session, connection=None):
    import gradio as gr

    session = session or new_session()
    try:
        session["active_upload"] = services()[1].uploads.register(photo, mode, pressure, confirmed)
    except (ValueError, OSError) as exc:
        raise gr.Error(str(exc)) from exc
    text = (
        "Analyze the uploaded fish image using "
        + model_label(session["active_upload"])
        + ". Explain the prediction, the model used, and the evidence."
    )
    yield from respond(text, None, session, connection)


def prepare_message(payload, selected_sample, session, service):
    session = session or new_session()
    text = (payload if isinstance(payload, str) else (payload or {}).get("text", "")).strip()
    files = [] if isinstance(payload, str) else (payload or {}).get("files", [])
    if not files:
        pending = session.get("pressure_review_pending")
        if pending and text.strip().casefold() in {
            "confirm pressure",
            "confirm pressure data",
            "confirm",
            "\u786e\u8ba4",
            "\u786e\u8ba4\u538b\u529b\u6570\u636e",
            "\u786e\u8ba4\u6570\u636e\u65e0\u8bef",
        }:
            session["active_upload"] = service.uploads.confirm_pressure(pending)
            session.pop("pressure_review_pending", None)
            text = session.pop("pressure_original_request", "Analyze the uploaded attachments.")
        return text, selected_sample, session
    images = [
        str(path)
        for path in files
        if Path(path).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    ]
    pressure = [str(path) for path in files if Path(path).suffix.lower() in PRESSURE_EXTENSIONS]
    if len(images) != 1 or len(pressure) > 1 or len(files) != len(images) + len(pressure):
        raise ValueError(
            "Attach one fish photo, or one photo plus one Excel, CSV, TXT, PDF, Word or JSON pressure document from the same fish. Two photos cannot replace pressure data."
        )
    mode = "fusion" if pressure else "vision"
    item = service.uploads.register(
        images[0], mode, pressure[0] if pressure else None, bool(pressure)
    )
    session["active_upload"] = item
    session.pop("pressure_review_pending", None)
    if item.get("pressure_review_required") and not item.get("pressure_review_confirmed"):
        session["pressure_review_pending"] = item["upload_id"]
    text = (
        (text or "Predict the aquaculture system of this fish and explain the evidence.")
        + "\n\nUploaded photo: "
        + Path(images[0]).name
        + ". Model selected automatically: "
        + model_label(item)
        + ". Analyze the current uploaded attachments."
    )
    if session.get("pressure_review_pending"):
        session["pressure_original_request"] = text
    return text, None, session


def submit_message(payload, selected_sample, session, connection=None):
    import gradio as gr

    require_connection(connection)
    try:
        text, selected_sample, session = prepare_message(
            payload, selected_sample, session, services()[1]
        )
    except (ValueError, OSError) as exc:
        raise gr.Error(str(exc)) from exc
    if session.get("pressure_review_pending"):
        audit, download = services()[1].uploads.review_pressure(session["pressure_review_pending"])
        rows = ["| Point | Fx (N) | Fy (N) | Fz (N) |", "|---|---:|---:|---:|"]
        for i, values in enumerate(audit["point_forces_N"]):
            rows.append("| " + str(i) + " | " + " | ".join(f"{v:.7g}" for v in values) + " |")
        rows.append("| Global | " + " | ".join(f"{v:.7g}" for v in audit["global_force_N"]) + " |")
        display = session.setdefault("display", [])
        display.append({"role": "user", "content": text})
        display.append(
            {
                "role": "assistant",
                "content": "**Review extracted pressure data**\n\nOCR or a point-index conversion was used. Check every index, sign, decimal and force value below against your document. Type **confirm pressure** only if the table is correct; otherwise upload a corrected file. Fusion inference has not run.\n\n"
                + "\n".join(rows),
            }
        )
        display.append(
            {
                "role": "assistant",
                "content": gr.File(value=download, label="Extracted pressure CSV", render=False),
            }
        )
        yield (
            session,
            gr.update(value=display, visible=True),
            gr.update(visible=False),
            gr.update(value={"text": "", "files": []}, interactive=True),
            "Review extracted pressure data before analysis",
            gr.update(interactive=True),
            gr.update(interactive=True),
            gr.update(interactive=True),
        )
        return
    yield from respond(text, selected_sample, session, connection)


def build_app():
    import gradio as gr

    _, service, _ = services()
    icon = brand_icon()
    with gr.Blocks(
        title="Fish Phenotype · Research Assistant", fill_height=True, fill_width=True
    ) as demo:
        session = gr.State(value=None)
        sample = gr.State(value=None)
        connection = gr.State(value=None, delete_callback=close_connection)
        with gr.Sidebar(width=260, open=True, elem_id="research-sidebar"):
            gr.HTML(
                '<div class="brand"><div class="brand-symbol" aria-hidden="true">'
                + icon
                + "</div><div><b>BassPheno</b><span>Multimodal Research Assistant</span></div></div>"
            )
            new_chat = gr.Button("+  New conversation", interactive=False, elem_id="new-chat")
            gr.HTML('<div class="nav-caption">Recent conversations</div>')
            history = gr.Radio(
                choices=history_choices(),
                value=None,
                label="Recent conversations",
                show_label=False,
                container=False,
                elem_id="chat-history",
            )
            gr.HTML('<div class="sidebar-space"></div>')
            configure = gr.Button("Change API connection", size="sm", elem_id="configure-api")
            api_status = gr.Markdown(
                "Not connected · Enter your API details to begin.", elem_id="api-status"
            )
        with gr.Column(elem_id="workspace"):
            gr.HTML(
                '<header class="topbar"><span>Research workspace <i>/</i> Chat</span><span class="language-pill">English</span></header>'
            )
            with gr.Column(elem_id="api-setup") as setup:
                gr.HTML(
                    '<div class="api-heading"><h1>Connect your AI assistant</h1><p>Enter your API details to start a conversation.</p></div>'
                )
                api_base = gr.Textbox(
                    label="API base URL",
                    value="",
                    placeholder="https://your-provider.example/v1",
                    elem_id="api-base",
                )
                api_key = gr.Textbox(
                    label="API key",
                    value="",
                    type="password",
                    placeholder="Paste your API key",
                    elem_id="api-key",
                )
                api_model = gr.Textbox(
                    label="Model name",
                    value="",
                    placeholder="Enter the model ID from your API provider",
                    elem_id="api-model",
                )
                connect = gr.Button("Connect and start", variant="primary", elem_id="connect-api")
                setup_status = gr.Markdown("", elem_id="setup-status")
                gr.Markdown(
                    "Use a Chat Completions-compatible HTTPS API with tool calling and streaming. "
                    "The connection test sends a short request. Your key is held only in this browser session on the server and is not saved to files or chat history."
                )
            with gr.Column(elem_id="thread-area", visible=False) as thread:
                welcome = gr.HTML(WELCOME_HTML.format(icon=icon), elem_id="welcome")
                chat = gr.Chatbot(
                    value=[],
                    visible=False,
                    show_label=False,
                    container=False,
                    height="100%",
                    scale=1,
                    min_height=180,
                    elem_id="conversation",
                    layout="bubble",
                    buttons=["copy"],
                    feedback_options=[],
                    group_consecutive_messages=True,
                    sanitize_html=True,
                )
            with gr.Column(elem_id="composer-area", visible=False) as composer:
                with gr.Column(elem_id="composer", min_width=0, scale=0):
                    question = gr.MultimodalTextbox(
                        value={"text": "", "files": []},
                        lines=2,
                        max_lines=6,
                        container=False,
                        show_label=False,
                        sources=["upload"],
                        file_count="multiple",
                        file_types=[
                            ".png",
                            ".jpg",
                            ".jpeg",
                            ".webp",
                            ".bmp",
                            ".tif",
                            ".tiff",
                            *PRESSURE_EXTENSIONS,
                        ],
                        submit_btn=False,
                        placeholder="Ask a question, or attach a fish photo and optional pressure data (Excel, CSV, TXT, PDF or Word)…",
                        elem_id="question-box",
                        autofocus=True,
                    )
                    with gr.Row(elem_id="composer-actions"):
                        send = gr.Button(
                            "Send ↑",
                            variant="primary",
                            min_width=88,
                            scale=0,
                            elem_id="send-message",
                        )
                phase = gr.Markdown(
                    "Enter to send · Shift + Enter for a new line", elem_id="phase-status"
                )
                gr.HTML(
                    '<div class="disclaimer">Responses are based on model evidence. Interpret them in the context of your study.</div>'
                )
        outputs = [session, chat, welcome, question, phase, send, new_chat, history]
        send.click(
            submit_message,
            [question, sample, session, connection],
            outputs,
            concurrency_id="research",
            concurrency_limit=1,
            api_name="respond",
            trigger_mode="once",
            show_progress="hidden",
        )
        question.submit(
            submit_message,
            [question, sample, session, connection],
            outputs,
            concurrency_id="research",
            concurrency_limit=1,
            api_name="respond_enter",
            trigger_mode="once",
            show_progress="hidden",
        )
        new_chat.click(reset_chat, outputs=outputs, api_name="new_chat", show_progress="hidden")
        history.input(
            restore_chat,
            inputs=history,
            outputs=outputs,
            api_name="restore_chat",
            show_progress="hidden",
        )
        connection_outputs = [
            connection,
            api_key,
            setup,
            thread,
            composer,
            api_status,
            new_chat,
            setup_status,
        ]
        connect.click(
            connect_api,
            [api_base, api_key, api_model, connection],
            connection_outputs,
            concurrency_id="research",
            concurrency_limit=1,
            api_name=False,
            show_progress="minimal",
        )
        configure.click(
            disconnect_api,
            connection,
            connection_outputs,
            concurrency_id="research",
            concurrency_limit=1,
            api_name=False,
            show_progress="hidden",
        )
    return demo


def launch_app(port=None, inbrowser=True):
    import gradio as gr

    cfg = load_config(load_credentials=False)
    theme = gr.themes.Base(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate",
        font=["Segoe UI", "Microsoft YaHei UI", "Arial", "sans-serif"],
    )
    return (
        build_app()
        .queue()
        .launch(
            server_name="127.0.0.1",
            server_port=port or int(cfg.get("server_port", 7860)),
            inbrowser=inbrowser,
            share=True,
            allowed_paths=[cfg["output_dir"]],
            theme=theme,
            favicon_path=str(BASE / "assets/favicon.png"),
            css_paths=[BASE / "assets/chat.css"],
            js=(BASE / "assets/chat.js").read_text(encoding="utf-8"),
            footer_links=[],
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    launch_app(inbrowser=not args.no_browser)
