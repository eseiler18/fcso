"""Instantiate the prior, objective, correction and regularization of an experiment from its config."""
import os

from fcso.optimizer import FlowAnchor, LatentNormPenalty
from fcso.utils import asset


def build_prior(cfg, device):
    p = cfg["prior"]
    if p["type"] == "deepsdf":
        from fcso.priors.shapenet import DeepSDFPrior
        return DeepSDFPrior(asset(cfg, p["weights"]), asset(cfg, p["init_latents"]), device, p["mesh_resolution"])
    if p["type"] == "vecset":
        from fcso.priors.shapenet import VecSetPrior
        return VecSetPrior(asset(cfg, p["weights"]), asset(cfg, p["init_latents"]), device, p["mesh_resolution"])
    if p["type"] == "hunyuan":
        from fcso.priors.hunyuan import HunyuanPrior
        # HUNYUAN3D_PATH: local copy of the Hugging Face repository, to avoid downloading it.
        model_path = os.environ.get("HUNYUAN3D_PATH", p["model_path"])
        return HunyuanPrior(asset(cfg, p["shapes_dir"]), device, model_path, p["subfolder"])
    raise ValueError(f"Unknown prior: {p['type']}")


def build_objective(cfg, device):
    o = dict(cfg["objective"])
    kind = o.pop("type")
    if kind == "volume":
        from fcso.objectives.volume import VolumeObjective
        return VolumeObjective(device, **o)
    if kind == "drag":
        from fcso.objectives.drag import DragObjective
        return DragObjective(asset(cfg, o["surrogate_weights"]), asset(cfg, o["surrogate_specs"]), device, o["grid_resolution"])
    if kind == "compliance":
        from fcso.objectives.compliance import ComplianceObjective
        return ComplianceObjective(asset(cfg, cfg["prior"]["shapes_dir"]), device, **o)
    raise ValueError(f"Unknown objective: {kind}")


def build_corrector(cfg, prior, device):
    c = cfg["correction"]
    if c["type"] == "cfg_flow":
        from fcso.flows.shapenet import CFGFlowCorrector, load_flow
        flow = load_flow(c["architecture"], asset(cfg, c["flow"]), device)
        return CFGFlowCorrector(flow, c["t_start"], c["schedule_steps"], c["cfg_scale"])
    if c["type"] == "euler_flow":
        from fcso.flows.hunyuan import EulerFlowCorrector
        return EulerFlowCorrector(prior, c["noise_level"], c["step_size"])
    raise ValueError(f"Unknown correction: {c['type']}")


def build_regularizer(cfg, corrector):
    r = cfg["regularization"]
    if r["type"] == "latent_norm":
        return LatentNormPenalty(r["rho"])
    if r["type"] == "flow_anchor":
        return FlowAnchor(corrector, r["weight"])
    raise ValueError(f"Unknown regularization: {r['type']}")
