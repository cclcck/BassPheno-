import settings  # noqa: F401 - initialize runtime settings before numerical imports
from pathlib import Path
import csv
import numpy as np
import torch
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from image_display import overlay_on_original


def gradcam(model, state, target):
    with torch.enable_grad():
        activation = state["activation"].detach().requires_grad_(True)
        v = model.visual_embedding(activation)
        score = (
            model.visual_logits(v)
            if state.get("inference_mode") == "vision"
            else model.head(torch.cat((v, state["pressure"].detach()), 1))
        )[0, target]
        gradient = torch.autograd.grad(score, activation)[0]
        cam = (
            (gradient.mean((2, 3), keepdim=True) * activation)
            .sum(1)
            .relu()[0]
            .detach()
            .cpu()
            .numpy()
        )
    return cam / (float(cam.max()) + 1e-12)


def decompose(model, state, target, rival):
    """Split the nonlinear margin change between the two embeddings."""
    with torch.no_grad():
        visual, pressure = state["visual"], state["pressure"]
        zero_visual, zero_pressure = torch.zeros_like(visual), torch.zeros_like(pressure)
        probes = torch.cat(
            [
                torch.cat((v, p), 1)
                for v, p in (
                    (zero_visual, zero_pressure),
                    (visual, zero_pressure),
                    (zero_visual, pressure),
                )
            ]
        )
        logits = model.head(probes)
        reference, visual_only, pressure_only = (logits[:, target] - logits[:, rival]).tolist()
        total = float(state["logits"][target] - state["logits"][rival])
        visual_margin = 0.5 * ((visual_only - reference) + (total - pressure_only))
        pressure_margin = 0.5 * ((pressure_only - reference) + (total - visual_only))
    return {
        "target_class_id": target + 1,
        "rival_class_id": rival + 1,
        "visual_margin": visual_margin,
        "pressure_margin": pressure_margin,
        "reference_margin": reference,
        "total_margin": total,
        "neutral_pressure_embedding_prediction": int(logits[1].argmax()) + 1,
        "method": "Two-modality Shapley attribution with zero embeddings as reference",
        "interpretation": "Visual and pressure contributions average each modality's marginal effect "
        "across the two orders of addition. Their sum plus the reference margin "
        "equals the observed logit margin. The zero-embedding reference is an "
        "inference-time comparison within the MLP, distinct from the separately trained visual classifier.",
    }


def pressure_ig(model, state, target, rival, steps=64):
    x = state["raw_points"].detach()
    g = state["raw_global"].detach()
    x0 = model.point_reference[None]
    g0 = model.global_reference[None]
    visual = state["visual"].detach()

    def value(p, glob):
        logits = model.head(
            torch.cat((visual.expand(len(p), -1), model.pressure_embedding(p, glob)), 1)
        )
        return logits[:, target] - logits[:, rival]

    with torch.no_grad():
        actual = float(value(x, g)[0])
        reference = float(value(x0, g0)[0])
        expected = actual - reference
    steps = max(16, min(int(steps), 512))
    while True:
        gx = torch.zeros_like(x)
        gg = torch.zeros_like(g)
        with torch.enable_grad():
            for start in range(0, steps + 1, 32):
                ids = torch.arange(start, min(start + 32, steps + 1), device=model.device)
                a = ids.to(x.dtype) / steps
                px = (x0 + a[:, None, None] * (x - x0)).detach().requires_grad_(True)
                pg = (g0 + a[:, None] * (g - g0)).detach().requires_grad_(True)
                dx, dg = torch.autograd.grad(value(px, pg).sum(), (px, pg))
                weights = torch.ones_like(a)
                weights[(ids == 0) | (ids == steps)] = 0.5
                gx += (dx * weights[:, None, None]).sum(0, keepdim=True) / steps
                gg += (dg * weights[:, None]).sum(0, keepdim=True) / steps
        ax = ((x - x0) * gx)[0].cpu().numpy()
        ag = ((g - g0) * gg)[0].cpu().numpy()
        error = expected - float(ax.sum() + ag.sum())
        if abs(error) <= max(0.02, 0.02 * abs(expected)) or steps >= 512:
            break
        steps *= 2
    signed = ax.sum(1)
    absolute = np.abs(ax).sum(1)
    top = np.argsort(-absolute)[:5]
    return {
        "point_channel_attributions": ax,
        "point_signed": signed,
        "point_absolute": absolute,
        "global_attributions": ag,
        "steps": steps,
        "completeness_residual": error,
        "expected_score_difference": expected,
        "observed_fusion_margin": actual,
        "reference_input_fusion_margin": reference,
        "completeness_ok": abs(error) <= max(0.02, 0.02 * abs(expected)),
        "top_points": [
            {
                "array_index": int(i),
                "point_id": f"p{i:02d}",
                "signed_attribution": float(signed[i]),
                "absolute_importance": float(absolute[i]),
            }
            for i in top
        ],
        "baseline": "The reference uses the fixed-split training mean for each point and channel and for the overall force features. Point IDs are held fixed.",
        "scope": "Attributions explain the change in the target-minus-rival logit margin relative to the training reference. p00-p24 are array indices; any SDK or anatomical mapping requires verification.",
    }


def save_explanations(folder, state, cam, contribution, ig):
    folder = Path(folder)
    state["image"].save(folder / "original.png")
    image = state["image"].resize((224, 224), Image.Resampling.BILINEAR)
    image.save(folder / "input_224.png")
    np.save(folder / "gradcam_7x7.npy", cam)
    overlay_on_original(state["image"], cam).save(folder / "gradcam_overlay.png")
    overlay_on_original(image, cam).save(folder / "gradcam_overlay_224.png")
    if contribution is None or ig is None:
        return
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "svg.fonttype": "none"})
    vals = [contribution[k] for k in ["visual_margin", "pressure_margin", "reference_margin"]]
    fig, ax = plt.subplots(figsize=(5.6, 3))
    ax.bar(
        ["Vision", "Fingerpad pressure", "Reference"], vals, color=["#4575A8", "#2B9D80", "#999999"]
    )
    ax.axhline(0, color="black", lw=0.7)
    ax.set_ylabel("Target minus comparison logit")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ["svg", "png"]:
        fig.savefig(folder / f"modality_contributions.{ext}", dpi=180)
    plt.close(fig)
    np.savez_compressed(
        folder / "pressure_attributions.npz",
        point_channel=ig["point_channel_attributions"],
        global_force=ig["global_attributions"],
    )
    with (folder / "pressure_points.csv").open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["array_index", "point_id", "signed_attribution", "absolute_importance"])
        wr.writerows(
            (i, f"p{i:02d}", float(ig["point_signed"][i]), float(ig["point_absolute"][i]))
            for i in range(25)
        )
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.3), gridspec_kw={"height_ratios": [2, 1.2]})
    vals = ig["point_signed"]
    axes[0].bar(range(25), vals, color=np.where(vals >= 0, "#2B9D80", "#D77E42"))
    axes[0].set_xticks(range(25), [f"p{i:02d}" for i in range(25)], rotation=70)
    axes[0].set_title("Point-level signed attribution")
    vals = ig["global_attributions"]
    axes[1].bar(
        ["Fx", "Fy", "Fz", "Force norm"], vals, color=np.where(vals >= 0, "#2B9D80", "#D77E42")
    )
    for ax in axes:
        ax.axhline(0, color="black", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel("IG attribution")
    fig.tight_layout()
    for ext in ["svg", "png"]:
        fig.savefig(folder / f"pressure_importance.{ext}", dpi=180)
    plt.close(fig)
