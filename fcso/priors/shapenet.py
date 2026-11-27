"""Category-specific priors trained on ShapeNet: DeepSDF (one 256-d vector) and 3DShape2VecSet (256 x 8 vector set)."""
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from fcso.mesh import extract_mesh


class LatentSDFPrior:
    """Frozen SDF decoder plus the initial latent of every shape to optimize."""

    def __init__(self, decoder, init_latents_path, device, mesh_resolution=128):
        self.decoder = decoder.to(device).eval().requires_grad_(False)
        data = torch.load(init_latents_path, map_location="cpu")
        self.ids = data["ids"]
        self.latents = data["latents"]
        self.device = device
        self.mesh_resolution = mesh_resolution

    def load_shape(self, shape_id):
        return self.latents[self.ids.index(shape_id)].to(self.device).reshape(self.latent_shape)

    def sdf(self, z, xyz):
        """SDF values (N,) of latent `z` at points `xyz` (N, 3); differentiable w.r.t. both."""
        raise NotImplementedError

    def mesh(self, z):
        return extract_mesh(lambda xyz: self.sdf(z, xyz), self.mesh_resolution, self.device)


# --------------------------------------------------------------------------- DeepSDF

class LipschitzLinear(nn.Module):
    """Linear layer with a learned Lipschitz bound (Liu et al., 2022)."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.c = nn.Parameter(torch.empty(1))

    def forward(self, x):
        scale = torch.clamp(F.softplus(self.c) / self.weight.abs().sum(1), max=1.0)
        return F.linear(x, self.weight * scale.unsqueeze(1), self.bias)


def deepsdf_decoder(latent_dim=256, hidden_dim=512, n_layers=8):
    dims = [latent_dim + 3] + [hidden_dim] * (n_layers - 1) + [1]
    layers = []
    for i, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(LipschitzLinear(d_in, d_out))
        if i < n_layers - 1:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class DeepSDFPrior(LatentSDFPrior):
    latent_shape = (1, 256)

    def __init__(self, weights_path, init_latents_path, device, mesh_resolution=128):
        decoder = deepsdf_decoder()
        decoder.load_state_dict(torch.load(weights_path, map_location="cpu"))
        super().__init__(decoder, init_latents_path, device, mesh_resolution)

    def sdf(self, z, xyz):
        z = z.reshape(1, 1, -1).expand(1, len(xyz), -1)
        return self.decoder(torch.cat([z, xyz.unsqueeze(0)], dim=-1)).reshape(-1)


# --------------------------------------------------------------------------- 3DShape2VecSet (decoder only)

class PreNorm(nn.Module):
    def __init__(self, dim, fn, context_dim=None):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)
        self.norm_context = nn.LayerNorm(context_dim) if context_dim is not None else None

    def forward(self, x, context=None):
        if self.norm_context is not None:
            context = self.norm_context(context)
        return self.fn(self.norm(x), context=context)


class GEGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim * mult * 2), GEGLU(), nn.Linear(dim * mult, dim))

    def forward(self, x, context=None):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64):
        super().__init__()
        inner_dim = dim_head * heads
        self.scale = dim_head**-0.5
        self.heads = heads
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(context_dim or query_dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, query_dim)

    def forward(self, x, context=None):
        context = x if context is None else context
        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> (b h) n d", h=self.heads) for t in (q, k, v))
        attn = (torch.einsum("b i d, b j d -> b i j", q, k) * self.scale).softmax(dim=-1)
        out = rearrange(torch.einsum("b i j, b j d -> b i d", attn, v), "(b h) n d -> b n (h d)", h=self.heads)
        return self.to_out(out)


class PointEmbed(nn.Module):
    def __init__(self, hidden_dim=48, dim=128):
        super().__init__()
        freqs = torch.pow(2, torch.arange(hidden_dim // 6)).float() * np.pi
        zeros = torch.zeros(hidden_dim // 6)
        basis = torch.stack([torch.cat([freqs, zeros, zeros]), torch.cat([zeros, freqs, zeros]), torch.cat([zeros, zeros, freqs])])
        self.register_buffer("basis", basis)
        self.mlp = nn.Linear(hidden_dim + 3, dim)

    def forward(self, x):
        proj = torch.einsum("bnd,de->bne", x, self.basis)
        return self.mlp(torch.cat([proj.sin(), proj.cos(), x], dim=2))


class VecSetDecoder(nn.Module):
    def __init__(self, latent_dim=8, n_layers=12, hidden_dim=512, heads=8, dim_head=64):
        super().__init__()
        self.point_embed = PointEmbed(dim=hidden_dim)
        self.layers = nn.ModuleList([
            nn.ModuleList([
                PreNorm(hidden_dim, Attention(hidden_dim, heads=heads, dim_head=dim_head)),
                PreNorm(hidden_dim, FeedForward(hidden_dim)),
            ])
            for _ in range(n_layers)
        ])
        self.decoder_cross_attn = PreNorm(hidden_dim, Attention(hidden_dim, hidden_dim, heads=1, dim_head=hidden_dim), context_dim=hidden_dim)
        self.to_outputs = nn.Sequential(nn.Linear(hidden_dim, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
        self.proj = nn.Linear(latent_dim, hidden_dim)

    # The checkpoints store the full VAE as a list of its submodules; the encoder parts are dropped.
    CHECKPOINT_KEYS = {"1": "point_embed", "2": "layers", "3": "decoder_cross_attn", "4": "to_outputs", "5": "proj"}

    def load_vae_checkpoint(self, path):
        state = torch.load(path, map_location="cpu")
        state = {f"{self.CHECKPOINT_KEYS[k.split('.', 1)[0]]}.{k.split('.', 1)[1]}": v
                 for k, v in state.items() if k.split(".", 1)[0] in self.CHECKPOINT_KEYS}
        self.load_state_dict(state)

    def forward(self, z, queries):
        x = self.proj(z)
        for self_attn, self_ff in self.layers:
            x = self_attn(x) + x
            x = self_ff(x) + x
        return self.to_outputs(self.decoder_cross_attn(self.point_embed(queries), context=x))


class VecSetPrior(LatentSDFPrior):
    latent_shape = (1, 256, 8)

    def __init__(self, weights_path, init_latents_path, device, mesh_resolution=128):
        decoder = VecSetDecoder()
        decoder.load_vae_checkpoint(weights_path)
        super().__init__(decoder, init_latents_path, device, mesh_resolution)

    def sdf(self, z, xyz):
        return self.decoder(z, xyz.unsqueeze(0)).reshape(-1)
