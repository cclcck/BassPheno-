import settings  # noqa: F401 - initialize runtime settings before numerical imports
import sys
import importlib.metadata
import json
from pathlib import Path
from settings import load_config
from deepseek_client import DeepSeekClient

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    print("Python:", sys.executable)
    for name in ["torch", "torchvision", "numpy", "Pillow", "matplotlib", "requests", "gradio"]:
        try:
            print(name, importlib.metadata.version(name))
        except importlib.metadata.PackageNotFoundError:
            print(name, "not installed")
    root = Path(cfg["project_root"])
    print("Dataset directory exists:", root.exists(), root)
    if root.exists():
        from data_loader import FishDataset

        data = FishDataset(root)
        print(
            "Valid paired records:",
            len(data.rows),
            "Fixed split:",
            {k: len(v) for k, v in data.plan.items()},
        )
    print("DeepSeek API:", json.dumps(DeepSeekClient(cfg).health(), ensure_ascii=False, indent=2))
