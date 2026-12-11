import settings  # noqa: F401 - initialize runtime settings before numerical imports
from pathlib import Path
from functools import lru_cache
import hashlib
import os
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image


class SurfacePointNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.point_id = nn.Embedding(25, 8)
        self.point_encoder = nn.Sequential(
            nn.Linear(19, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(0.08),
        )
        self.global_encoder = nn.Sequential(nn.Linear(4, 16), nn.LayerNorm(16), nn.GELU())
        self.embedding_head = nn.Sequential(
            nn.Linear(112, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(48, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.classifier = nn.Linear(32, 6)

    def forward(self, points, glob):
        ids = self.point_id(torch.arange(25, device=points.device))[None].expand(
            len(points), -1, -1
        )
        x = self.point_encoder(torch.cat((points, ids), -1))
        return self.embedding_head(torch.cat((x.mean(1), x.amax(1), self.global_encoder(glob)), 1))


VISION_LABEL = "Vision-only model · ConvNeXt-Tiny"
FUSION_LABEL = "BassVP-Net · ConvNeXt-Tiny + PointNet (MLP concatenation)"
CAM_LAYER = "ConvNeXt-Tiny.features (final stage output)"
WEIGHT_ROOT = Path(
    os.environ.get("BASSPHENO_WEIGHTS_DIR", settings.BASE / "bassvp_weights")
).expanduser()


class BassVPModel:
    def __init__(self, dataset, device):
        self.device = torch.device(device)
        paths = [WEIGHT_ROOT / name for name in ("visual.pt", "pointnet.pt", "concat_mlp.pt")]
        vc = torch.load(paths[0], map_location="cpu", weights_only=True)
        # The trusted, locally trained PointNet checkpoint includes NumPy normalization arrays.
        pc = torch.load(paths[1], map_location="cpu", weights_only=False)
        hc = torch.load(paths[2], map_location="cpu", weights_only=True)
        train = dataset.plan["train"]
        if any(checkpoint["train_indices"] != train for checkpoint in (vc, pc, hc)):
            raise ValueError("Checkpoint training indices do not match the fixed split.")
        if vc["validation_indices"] != dataset.plan["val"]:
            raise ValueError("Vision checkpoint validation indices do not match the fixed split.")

        self.visual = models.convnext_tiny(weights=None)
        self.visual.classifier[-1] = nn.Linear(768, 6)
        self.visual.load_state_dict(vc["state_dict"])
        self.pressure = SurfacePointNet()
        self.pressure.load_state_dict(pc["state_dict"])
        self.head = nn.Sequential(
            nn.Linear(800, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 6)
        )
        self.head.load_state_dict(hc["state_dict"])
        for model in (self.visual, self.pressure, self.head):
            model.to(self.device).eval().requires_grad_(False)

        norm = pc["normalization"]
        keys = {
            "pm": "point_mean",
            "ps": "point_std",
            "gm": "global_mean",
            "gs": "global_std",
            "tm": "touch_mean",
            "ts": "touch_std",
        }
        for attr, key in keys.items():
            setattr(self, attr, torch.as_tensor(norm[key], dtype=torch.float32, device=self.device))
        if any(torch.any(t <= 0) for t in (self.ps, self.gs, self.ts)):
            raise ValueError("Standardization standard deviations must be positive.")
        self.point_reference = torch.as_tensor(dataset.points[train].mean(0), device=self.device)
        self.global_reference = torch.as_tensor(dataset.glob[train].mean(0), device=self.device)
        self.checkpoints = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def visual_embedding(self, activation):
        return self.visual.classifier[:-1](self.visual.avgpool(activation))

    def visual_logits(self, embedding):
        return self.visual.classifier[-1](embedding)

    def pressure_embedding(self, p, g):
        return (self.pressure((p - self.pm) / self.ps, (g - self.gm) / self.gs) - self.tm) / self.ts

    def forward(self, sample):
        image = Image.open(sample["image_path"]).convert("RGB")
        p = torch.as_tensor(sample["points"], device=self.device)[None]
        g = torch.as_tensor(sample["glob"], device=self.device)[None]
        with torch.no_grad():
            activation = self.visual.features(self.transform(image)[None].to(self.device))
            v = self.visual_embedding(activation)
            t = self.pressure_embedding(p, g)
            logits = self.head(torch.cat((v, t), 1))[0]
            baseline = self.visual_logits(v)[0]
        return {
            "image": image,
            "activation": activation,
            "visual": v,
            "pressure": t,
            "logits": logits,
            "probabilities": logits.softmax(0).cpu().numpy(),
            "baseline_probabilities": baseline.softmax(0).cpu().numpy(),
            "raw_points": p,
            "raw_global": g,
        }

    def forward_vision(self, image_path):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        with torch.no_grad():
            activation = self.visual.features(self.transform(image)[None].to(self.device))
            visual = self.visual_embedding(activation)
            logits = self.visual_logits(visual)[0]
        return {
            "image": image,
            "activation": activation,
            "visual": visual,
            "logits": logits,
            "probabilities": logits.softmax(0).cpu().numpy(),
            "inference_mode": "vision",
        }


class ModelService:
    def __init__(self, dataset, cfg):
        self.dataset = dataset
        self.cfg = cfg
        torch.set_num_threads(int(cfg.get("torch_threads", 4)))
        d = cfg.get("device", "cpu")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if d == "auto" else d
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError(
                "CUDA is unavailable in this PyTorch installation. Set device=cpu in config.json."
            )

    @lru_cache(maxsize=1)
    def deployed(self):
        return BassVPModel(self.dataset, self.device)
