from pathlib import Path
import hashlib
import os
import shutil


def prepare_share_binary():
    if os.name != "nt":
        return
    import gradio.tunneling as tunnel

    tunnel.Tunnel.download_binary()
    original = Path(tunnel.BINARY_PATH)
    if original.suffix.lower() == ".exe":
        return
    expected = tunnel.CHECKSUMS.get(tunnel.BINARY_URL)
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    if not expected or digest != expected:
        raise RuntimeError("The tunnel binary did not pass the published SHA-256 check.")
    folder = Path(__file__).resolve().parent / ".runtime"
    folder.mkdir(exist_ok=True)
    executable = folder / (original.name + ".exe")
    if not executable.exists() or hashlib.sha256(executable.read_bytes()).hexdigest() != digest:
        shutil.copy2(original, executable)
    if hashlib.sha256(executable.read_bytes()).hexdigest() != digest:
        raise RuntimeError("The tunnel binary copy did not pass verification.")
    tunnel.BINARY_PATH = str(executable)
