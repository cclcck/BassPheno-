from pathlib import Path
import json
import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
BASE = Path(__file__).resolve().parent
os.environ.setdefault("GRADIO_TEMP_DIR", str(BASE / ".gradio_cache"))
CLASSES = [
    ("\u571f\u5858\u517b\u6b96", "Earthen Pond Aquaculture"),
    ("\u9732\u5929\u5706\u6876\u517b\u6b96", "Land-based Circular Tank"),
    ("\u7f51\u7bb1\u517b\u6b96", "Cage Aquaculture"),
    ("\u5ba4\u5185\u5faa\u73af\u6c34\u517b\u6b96", "Recirculating Aquaculture System"),
    ("\u540a\u6c34\u51c0\u517b", "Fish Depuration"),
    ("\u8dd1\u9053\u517b\u6b96", "In-Pond Raceway System"),
]


def load_api_key_file(key_env):
    if key_env in os.environ:
        return
    path = BASE / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, separator, value = line.strip().partition("=")
        if separator and name.strip() == key_env:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
                value = value[1:-1]
            if value:
                os.environ[key_env] = value
            return


def load_config(load_credentials=True):
    cfg = json.loads((BASE / "config.json").read_text(encoding="utf-8-sig"))
    if load_credentials:
        load_api_key_file(cfg.get("deepseek_api_key_env", "DEEPSEEK_API_KEY"))
    dataset_path = Path(os.getenv("BASSPHENO_DATA_ROOT", cfg["project_root"])).expanduser()
    cfg["project_root"] = str((BASE / dataset_path).resolve())
    p = Path(cfg["output_dir"]).expanduser()
    cfg["output_dir"] = str((p if p.is_absolute() else BASE / p).resolve())
    return cfg


def class_info(index):
    cn, en = CLASSES[int(index)]
    return {"class_id": int(index) + 1, "name_cn": cn, "name_en": en}
