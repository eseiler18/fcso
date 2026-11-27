import numpy as np
import torch

from fcso.mesh import SdfGridFiller
from fcso.objectives.surrogate import load_surrogate, predict_pressure

AIR_DENSITY = 1.205  # kg/m^3
INFLOW_SPEED = 30.0  # m/s


def frontal_area(mesh, rays_per_dim=256):
    """Frontal area seen along -x, estimated by ray casting."""
    (_, y_min, z_min), (_, y_max, z_max) = mesh.bounds
    yz = np.stack(np.meshgrid(np.linspace(y_min, y_max, rays_per_dim), np.linspace(z_min, z_max, rays_per_dim), indexing="xy"), axis=-1).reshape(-1, 2)
    origins = np.concatenate([np.full_like(yz[:, :1], 2.0), yz], axis=1)
    hits = mesh.ray.intersects_any(origins, [[-1.0, 0.0, 0.0]] * len(origins))
    return (y_max - y_min) * (z_max - z_min) * hits.mean()


def pressure_drag_coefficient(pressure, verts, faces, area):
    """C_d = 2 F_x / (rho U^2 A), with F_x the pressure force integrated over the faces."""
    face_pressure = pressure[faces].mean(-1, keepdim=True)
    vector_areas = torch.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]], dim=-1) / 2
    drag_force = (AIR_DENSITY * face_pressure * vector_areas)[:, 0].sum()
    return 2 * drag_force / (AIR_DENSITY * INFLOW_SPEED**2 * area)


class DragObjective:
    """Pressure drag of the marching-cubes mesh predicted by the surrogate.

    The gradient w.r.t. the mesh vertices is pushed to the SDF through the surface normals
    (dL/ds = -dL/dv . n), then to the latent through the decoder.
    """

    def __init__(self, surrogate_weights, surrogate_specs, device, grid_resolution=128):
        self.surrogate = load_surrogate(surrogate_weights, surrogate_specs, device)
        self.grid = SdfGridFiller(grid_resolution, device)
        self.device = device

    def reset(self, prior, z0, shape_id):
        # The reference area is the frontal area of the initial shape and stays fixed.
        with torch.no_grad():
            self.area = frontal_area(self.grid.mesh(lambda xyz: prior.sdf(z0, xyz)))

    def __call__(self, prior, z):
        mesh = self.grid.mesh(lambda xyz: prior.sdf(z.detach(), xyz))
        verts = torch.tensor(mesh.vertices, dtype=torch.float32, device=self.device, requires_grad=True)
        faces = torch.tensor(mesh.faces, device=self.device)

        drag = pressure_drag_coefficient(predict_pressure(self.surrogate, mesh, verts), verts, faces, self.area)
        dl_dv = torch.autograd.grad(drag, verts)[0]

        sdf = prior.sdf(z, verts)
        normals = torch.autograd.grad(sdf.sum(), verts, create_graph=False, retain_graph=True)[0]
        normals = normals / (normals.norm(dim=1, keepdim=True) + 1e-8)
        dl_ds = -(dl_dv * normals).sum(-1)
        return (dl_ds.detach() * sdf).sum(), drag.item()

    def update(self, value):
        pass
