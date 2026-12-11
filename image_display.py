from pathlib import Path
import numpy as np
from PIL import Image
from matplotlib import colormaps


def overlay_on_original(image, cam, alpha=0.45):
    image = image.convert("RGB")
    cam = np.asarray(cam, dtype=np.float32)
    if cam.ndim != 2 or not cam.size or not np.isfinite(cam).all():
        raise ValueError("Grad-CAM must be a finite two-dimensional numerical array.")
    if not 0 <= alpha <= 1:
        raise ValueError("The heatmap overlay opacity must be between 0 and 1.")

    upsampled = np.asarray(Image.fromarray(cam).resize(image.size, Image.Resampling.BILINEAR))
    heat = colormaps["jet"](np.clip(upsampled, 0, 1), bytes=True)[..., :3]
    pixels = (1 - alpha) * np.asarray(image, dtype=np.float32) + alpha * heat
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def original_space_paths(files):
    original_path = Path(files["original"]) if files.get("original") else None
    if original_path is None or not original_path.is_file():
        return None, None
    with Image.open(original_path) as opened:
        original = opened.convert("RGB")
    overlay_path = Path(files["gradcam"]) if files.get("gradcam") else None
    if overlay_path is not None and overlay_path.is_file():
        with Image.open(overlay_path) as overlay:
            if overlay.size == original.size:
                return str(original_path), str(overlay_path)
    array_path = Path(files["gradcam_array"]) if files.get("gradcam_array") else None
    if array_path is None or not array_path.is_file():
        return str(original_path), None
    restored_path = original_path.parent / "gradcam_overlay_original.png"
    if restored_path.is_file():
        with Image.open(restored_path) as restored:
            if restored.size == original.size:
                return str(original_path), str(restored_path)
    cam = np.load(array_path, allow_pickle=False)
    overlay_on_original(original, cam).save(restored_path)
    return str(original_path), str(restored_path)
