"""Objective-conditioned flow-matching models of the ShapeNet latent spaces (classifier-free guidance, Eq. 7).

Convention: t = 0 is noise, t = 1 is data. The condition is the objective value (volume or drag) of the shape.
"""
import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


class CFGFlow(nn.Module):
    """Base class: `forward(x, t, cond, use_cond)` returns the velocity, conditional or not."""

    def guided_velocity(self, x, t, cond, cfg_scale):
        v_cond = self(x, t, cond, use_cond=True)
        v_uncond = self(x, t, cond, use_cond=False)
        return v_uncond + cfg_scale * (v_cond - v_uncond)


# --------------------------------------------------------------------------- MLP flow (DeepSDF latents)

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000) / (half - 1)))
        args = t[:, None] * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, dim, emb_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim)
        self.emb_proj = nn.Linear(emb_dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, x, emb):
        h = self.norm1(x) + self.emb_proj(F.silu(emb))
        h = F.silu(self.linear1(h))
        return x + self.linear2(self.norm2(h))


class MLPFlow(CFGFlow):
    def __init__(self, input_dim=256, hidden_dim=512, time_dim=256, num_layers=6):
        super().__init__()
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(time_dim), nn.Linear(time_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.cond_proj = nn.Sequential(nn.Linear(1, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.null_emb = nn.Parameter(torch.zeros(time_dim))
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, time_dim) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(self, x, t, cond, use_cond=True):
        c_emb = self.cond_proj(cond) if use_cond else self.null_emb.expand(x.shape[0], -1)
        emb = self.time_mlp(t) + c_emb
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h, emb)
        return self.output_proj(self.final_norm(h))


# --------------------------------------------------------------------------- Transformer flow (VecSet latents)

class PositionalEmbedding(nn.Module):
    def __init__(self, num_channels, max_positions=10000):
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions

    def forward(self, t):
        freqs = torch.arange(self.num_channels // 2, dtype=torch.float32, device=t.device) / (self.num_channels // 2)
        freqs = (1 / self.max_positions) ** freqs
        t = t.ger(freqs.to(t.dtype))
        return torch.cat([t.cos(), t.sin()], dim=1)


class CrossAttention(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = context_dim or query_dim
        self.scale = dim_head**-0.5
        self.heads = heads
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, query_dim))

    def forward(self, x, context=None):
        context = x if context is None else context
        q, k, v = self.to_q(x), self.to_k(context), self.to_v(context)
        q, k, v = (rearrange(t, "b n (h d) -> (b h) n d", h=self.heads) for t in (q, k, v))
        attn = (torch.einsum("b i d, b j d -> b i j", q, k) * self.scale).softmax(dim=-1)
        out = rearrange(torch.einsum("b i j, b j d -> b i d", attn, v), "(b h) n d -> b n (h d)", h=self.heads)
        return self.to_out(out)


class GEGLU(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        # Index 1 was a (disabled) dropout layer; kept so the checkpoint keys line up.
        self.net = nn.Sequential(GEGLU(dim, dim * mult), nn.Identity(), nn.Linear(dim * mult, dim))

    def forward(self, x):
        return self.net(x)


class AdaLayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, dim * 2)
        self.layernorm = nn.LayerNorm(dim, elementwise_affine=False)

    def forward(self, x, t_emb):
        scale, shift = self.linear(t_emb).chunk(2, dim=2)
        return self.layernorm(x) * (1 + scale) + shift


class LayerScale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class TransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, d_head, context_dim):
        super().__init__()
        self.attn1 = CrossAttention(dim, heads=n_heads, dim_head=d_head)
        self.ff = FeedForward(dim)
        self.attn2 = CrossAttention(dim, context_dim=context_dim, heads=n_heads, dim_head=d_head)
        self.norm1, self.norm2, self.norm3 = AdaLayerNorm(dim), AdaLayerNorm(dim), AdaLayerNorm(dim)
        self.ls1, self.ls2, self.ls3 = LayerScale(dim), LayerScale(dim), LayerScale(dim)

    def forward(self, x, t_emb, context):
        x = self.ls1(self.attn1(self.norm1(x, t_emb))) + x
        x = self.ls2(self.attn2(self.norm2(x, t_emb), context=context)) + x
        return self.ls3(self.ff(self.norm3(x, t_emb))) + x


class LatentArrayTransformer(nn.Module):
    def __init__(self, in_channels, t_channels=256, n_heads=8, d_head=64, depth=12):
        super().__init__()
        inner_dim = n_heads * d_head
        self.proj_in = nn.Linear(in_channels, inner_dim, bias=False)
        self.transformer_blocks = nn.ModuleList([TransformerBlock(inner_dim, n_heads, d_head, inner_dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(inner_dim)
        self.proj_out = nn.Linear(inner_dim, in_channels, bias=False)
        self.map_noise = PositionalEmbedding(t_channels)
        self.map_layer0 = nn.Linear(t_channels, inner_dim)
        self.map_layer1 = nn.Linear(inner_dim, inner_dim)

    def forward(self, x, t, context):
        t_emb = F.silu(self.map_layer1(F.silu(self.map_layer0(self.map_noise(t)[:, None]))))
        x = self.proj_in(x)
        for block in self.transformer_blocks:
            x = block(x, t_emb, context)
        return self.proj_out(self.norm(x))


class VecSetFlow(CFGFlow):
    def __init__(self, channels=8, n_heads=8, d_head=64, depth=12):
        super().__init__()
        self.model = LatentArrayTransformer(channels, n_heads=n_heads, d_head=d_head, depth=depth)
        self.cond_proj = nn.Linear(1, n_heads * d_head)
        self.null_emb = nn.Parameter(torch.zeros(1, 1, n_heads * d_head))

    def forward(self, x, t, cond, use_cond=True):
        context = self.cond_proj(cond).unsqueeze(1) if use_cond else self.null_emb.expand(x.shape[0], -1, -1)
        return self.model(x, t, context)


def load_flow(kind, path, device):
    flow = {"mlp": MLPFlow, "vecset": VecSetFlow}[kind]()
    flow.load_state_dict(torch.load(path, map_location="cpu"))
    return flow.to(device).eval().requires_grad_(False)


# --------------------------------------------------------------------------- Phase 2: flow-based correction

class CFGFlowCorrector:
    """Noise the latent to time `t_start` and integrate the guided flow back to t = 1 (RK4).

    The ODE schedule has `schedule_steps` uniform steps on [0, 1]; only the ones after `t_start` are taken.
    """

    def __init__(self, flow, t_start, schedule_steps=100, cfg_scale=1.0):
        self.flow = flow
        self.t_start = t_start
        self.schedule_steps = schedule_steps
        self.cfg_scale = cfg_scale

    @torch.no_grad()
    def __call__(self, z, objective_value):
        cond = torch.tensor([[objective_value]], device=z.device, dtype=z.dtype)
        x = (1 - self.t_start) * torch.randn_like(z) + self.t_start * z

        def velocity(x, t):
            return self.flow.guided_velocity(x, t, cond, self.cfg_scale)

        dt = 1.0 / self.schedule_steps
        for i in range(int(self.t_start * self.schedule_steps), self.schedule_steps):
            t = torch.tensor([i / self.schedule_steps], device=z.device)
            k1 = velocity(x, t)
            k2 = velocity(x + 0.5 * dt * k1, t + 0.5 * dt)
            k3 = velocity(x + 0.5 * dt * k2, t + 0.5 * dt)
            k4 = velocity(x + dt * k3, t + dt)
            x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x
