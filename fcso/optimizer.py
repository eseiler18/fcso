"""Flow-Corrected Shape Optimization (Algorithm 1).

Each cycle takes `steps_per_cycle` Adam steps on the objective (Phase 1), then replaces the latent by its
flow-based correction (Phase 2) and resets Adam. Optimization stops as soon as the objective has decreased
by `target_reduction` relative to its initial value; the latent at that point is the result.
"""
import logging
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


class LatentNormPenalty:
    """lambda * ||z||^2, with lambda = rho * ||grad O|| / ||grad R|| fixed at the first step (ShapeNet experiments)."""

    def __init__(self, rho):
        self.rho = rho

    def reset(self):
        self.weight = None

    def start_cycle(self, z):
        pass

    def __call__(self, z, objective_loss):
        if self.rho == 0:
            return 0.0
        penalty = z.square().sum(-1).mean()
        if self.weight is None:
            g_obj = torch.autograd.grad(objective_loss, z, retain_graph=True)[0]
            g_pen = torch.autograd.grad(penalty, z, retain_graph=True)[0]
            self.weight = (self.rho * g_obj.norm() / (g_pen.norm() + 1e-8)).item()
            logging.info(f"  latent-norm weight = {self.weight:.6f}")
        return self.weight * penalty


class FlowAnchor:
    """weight * MSE(z, anchor), where the anchor is the flow correction of z at the start of each cycle (Hunyuan3D)."""

    def __init__(self, corrector, weight):
        self.corrector = corrector
        self.weight = weight

    def reset(self):
        self.anchor = None

    def start_cycle(self, z):
        self.anchor = self.corrector(z.detach())

    def __call__(self, z, objective_loss):
        return self.weight * F.mse_loss(z, self.anchor)


@dataclass
class Result:
    latent: torch.Tensor
    reached_step: int = None  # step at which the target reduction was reached, None if never
    objective: list = field(default_factory=list)  # objective value before every gradient step


def optimize_shape(prior, objective, corrector, regularizer, z0, shape_id,
                   target_reduction, lr, steps_per_cycle, max_steps):
    objective.reset(prior, z0, shape_id)
    regularizer.reset()
    z = z0.clone().requires_grad_(True)
    adam = torch.optim.Adam([z], lr=lr)
    result = Result(latent=z0)

    for step in range(max_steps):
        if step % steps_per_cycle == 0:
            regularizer.start_cycle(z)

        loss, value = objective(prior, z)
        result.objective.append(value)
        reduction = (result.objective[0] - value) / result.objective[0]
        if step % 10 == 0:
            logging.info(f"  step {step:4d}  objective {value:.6g}  reduction {reduction:6.1%}")
        if reduction >= target_reduction:
            result.reached_step = step
            break

        # Phase 1: gradient step on the objective.
        loss = loss + regularizer(z, loss)
        adam.zero_grad()
        loss.backward()
        if torch.isfinite(z.grad).all():
            adam.step()
        else:  # as in the reference implementation, a non-finite gradient skips the step
            logging.warning(f"  step {step}: non-finite gradient, step skipped")
        objective.update(value)

        # Phase 2: flow-based correction, guided by the objective value reached.
        if (step + 1) % steps_per_cycle == 0:
            with torch.no_grad():
                z.copy_(corrector(z.detach(), value))
            adam = torch.optim.Adam([z], lr=lr)

    result.latent = z.detach()
    return result
