"""Feature extractors for the Fréchet / kernel distances: InceptionV3 and DINOv2 on renderings, OpenShape PointBERT on points."""
import re

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from huggingface_hub import hf_hub_download
from torch import nn
from torchvision.models import inception_v3

from fcso.metrics.render import render_views


class InceptionV3(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = inception_v3(weights="DEFAULT", transform_input=False)
        self.net.fc = nn.Identity()
        self.net.dropout = nn.Identity()

    def forward(self, images):
        return self.net(F.interpolate(images, size=(299, 299), mode="bilinear", align_corners=False))


class DINOv2(nn.Module):
    def __init__(self, name="dinov2_vits14"):
        super().__init__()
        self.net = torch.hub.load("facebookresearch/dinov2:main", name)
        self.transform = T.Compose([T.Resize((224, 224), antialias=True), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def forward(self, images):
        return self.net.forward_features(self.transform(images))["x_norm_clstoken"]


class OpenShape(nn.Module):
    """OpenShape PointBERT (no-LVIS) embedding of a point cloud, L2-normalized."""

    def __init__(self):
        super().__init__()
        from fcso.metrics.openshape.ppat_rgb import PointPatchTransformer

        self.net = PointPatchTransformer(dim=512, depth=12, heads=8, mlp_dim=1536, sa_dim=256, patches=256, prad=0.2, nsamp=32, in_dim=6)
        state = torch.load(hf_hub_download(repo_id="OpenShape/openshape-pointbert-no-lvis", filename="model.pt"), map_location="cpu")["state_dict"]
        self.net.load_state_dict({re.sub(r"^(module\.)?(ppat\.)?", "", k): v for k, v in state.items()}, strict=False)

    def forward(self, points):
        points = points - points.mean(dim=1, keepdim=True)
        points = points / points.norm(dim=-1, keepdim=True).max(dim=1, keepdim=True).values.clamp(min=1e-8)
        colors = torch.full_like(points, 0.4)  # untextured
        return F.normalize(self.net(torch.cat([points, colors], dim=-1).permute(0, 2, 1)), dim=-1)


class FeatureExtractor:
    """Features of a mesh for each backbone: (8 views, d) for images, (d,) for points."""

    def __init__(self, device, render_kwargs, num_points=10000):
        self.device = device
        self.render_kwargs = render_kwargs
        self.num_points = num_points
        self.inception = InceptionV3().eval().to(device)
        self.dino = DINOv2().eval().to(device)
        self.openshape = OpenShape().eval().to(device)

    @torch.no_grad()
    def __call__(self, mesh):
        points = torch.from_numpy(mesh.sample(self.num_points)).float().to(self.device).unsqueeze(0)
        images = render_views(mesh, self.device, **self.render_kwargs)
        images = torch.from_numpy(images).permute(0, 3, 1, 2).float().to(self.device)
        return {
            "inception": self.inception(images).cpu(),
            "dino": self.dino(images).cpu(),
            "openshape": self.openshape(points).squeeze(0).cpu(),
        }
