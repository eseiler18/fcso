"""Compliance (stiffness) objective of PhysiOpt on a voxelized version of the Hunyuan3D shape.

The shape is voxelized once from the initial latent (fixed FEM mesh); during optimization only the
element densities change. The compliance is minimized through an augmented-Lagrangian constraint
C <= C_thr with C_thr = ratio * C_init, as in the reference implementation.
"""
import json

import numpy as np
import torch
from scipy import ndimage

from fcso.objectives.fem import element_strain_energy, hex_grid


def largest_component(mask, res):
    """Keep the largest 26-connected component of a boolean mask over a res^3 element grid."""
    labels, n = ndimage.label(mask.reshape(res, res, res).cpu().numpy(), structure=np.ones((3, 3, 3)))
    if n == 0:
        return torch.zeros_like(mask)
    largest = np.argmax(np.bincount(labels.ravel())[1:]) + 1
    return torch.from_numpy(labels == largest).reshape(-1).to(mask.device)


def load_forces(path, nodes):
    """Spread the total force of `path` uniformly over the loaded nodes (bbox given as ratios of the node bounds)."""
    with open(path) as f:
        cfg = json.load(f)
    total = torch.tensor(cfg["force"], dtype=torch.float32, device=nodes.device)

    loaded = None
    if cfg.get("force_region_mode") == "bbox":
        lo, hi = nodes.min(0).values, nodes.max(0).values
        r = cfg["force_bbox_ratio"]
        loaded = torch.ones(len(nodes), dtype=torch.bool, device=nodes.device)
        for axis in range(3):
            a, b = sorted([lo[axis] + r[2 * axis] * (hi[axis] - lo[axis]), lo[axis] + r[2 * axis + 1] * (hi[axis] - lo[axis])])
            loaded &= (nodes[:, axis] >= a) & (nodes[:, axis] <= b)
    if loaded is None or loaded.sum() == 0:
        # Top-percent mode (also the fallback when the box is empty): the highest nodes along y.
        k = max(1, int(len(nodes) * cfg.get("force_top_percent", 0.05)))
        loaded = torch.zeros(len(nodes), dtype=torch.bool, device=nodes.device)
        loaded[torch.topk(nodes[:, 1], k).indices] = True

    forces = torch.zeros_like(nodes)
    forces[loaded] = total / loaded.sum()
    return forces


class ComplianceObjective:
    def __init__(self, shapes_dir, device, resolution=64, bound=0.8, youngs_modulus=5e8, poisson_ratio=0.3,
                 mass_density=650.0, density_min=0.01, sharpness=2.0, threshold_ratio=0.1, max_threshold=1e5,
                 lagrange_max=10.0, rho_init=1.0, rho_max=1000.0, rho_factor=2.0, rho_patience=5, guard_ratio=0.95):
        self.shapes_dir = shapes_dir
        self.device = device
        self.res = resolution
        self.bound = bound
        self.material = dict(youngs_modulus=youngs_modulus, poisson_ratio=poisson_ratio, mass_density=mass_density)
        self.density_min = density_min
        self.sharpness = sharpness
        self.threshold_ratio = threshold_ratio
        self.max_threshold = max_threshold
        self.lagrange_max = lagrange_max
        self.rho_init, self.rho_max, self.rho_factor, self.rho_patience = rho_init, rho_max, rho_factor, rho_patience
        self.guard_ratio = guard_ratio

    def occupancy(self, sdf):
        return torch.sigmoid(-sdf * self.res * self.sharpness)

    def element_density(self, prior, z):
        density = self.occupancy(prior.sdf(z, self.nodes))[self.elements].mean(1)
        return torch.clamp(density, self.density_min)

    def reset(self, prior, z0, shape_id):
        """Voxelize the initial shape, set boundary conditions and loads, and initialize the ALM state."""
        nodes, elements = hex_grid(self.res, self.bound, self.device)
        with torch.no_grad():
            sdf = prior.sdf(z0, nodes)
        # Keep every element touching the (slightly dilated) shape, then its largest component.
        solid = torch.any((sdf <= 2.0 / self.res)[elements], dim=1)
        solid = largest_component(solid, self.res - 1)
        node_ids, self.elements = torch.unique(elements[solid], return_inverse=True)
        self.nodes = nodes[node_ids]

        y = self.nodes[:, 1]
        self.fixed = y < y.min() + 0.05  # anchored base
        self.forces = load_forces(self.shapes_dir / shape_id / "force.json", self.nodes)

        with torch.no_grad():
            initial = self.strain_energy(self.element_density(prior, z0)).mean().item()
        self.threshold = min(initial * self.threshold_ratio, self.max_threshold)
        self.lagrange, self.rho, self.violations = 0.0, self.rho_init, 0

    def strain_energy(self, density):
        return element_strain_energy(self.nodes, self.elements, density.detach().float(), self.fixed, self.forces, **self.material)

    def __call__(self, prior, z):
        density = self.element_density(prior, z)
        energy = self.strain_energy(density)
        compliance = energy.mean().item()

        g = max(0.0, compliance / self.threshold - 1.0)
        if g == 0.0:
            return (z * 0).sum(), compliance

        # Sensitivity dC/d(density) = -energy (SIMP, p = 1), pulled back to the latent.
        grad = torch.autograd.grad((-energy * density).sum(), z)[0]
        weight = self.lagrange + self.rho * g
        max_grad = 1000.0 + min(weight * 10.0, 1000.0)
        scale = min(weight / self.threshold, max_grad * self.guard_ratio / (grad.norm().item() + 1e-8))
        return (scale * grad.detach() * z).sum(), compliance

    def update(self, compliance):
        """Augmented-Lagrangian update after each gradient step."""
        g = compliance / self.threshold - 1.0
        self.lagrange = min(max(0.0, self.lagrange + self.rho * g), self.lagrange_max)
        if g > 0:
            self.violations += 1
            if self.violations >= self.rho_patience:
                self.rho = min(self.rho * self.rho_factor, self.rho_max)
                self.violations = 0
        else:
            self.violations = 0
