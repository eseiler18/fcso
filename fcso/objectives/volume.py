import torch

from fcso.mesh import make_grid


class VolumeObjective:
    """Differentiable volume (Eq. 16): mean of sigmoid(-k * sdf) over a regular grid of [-1, 1]^3."""

    def __init__(self, device, grid_resolution=64, sharpness=100.0):
        self.xyz = make_grid(grid_resolution, device=device).reshape(-1, 3)
        self.sharpness = sharpness

    def reset(self, prior, z0, shape_id):
        pass

    def __call__(self, prior, z):
        volume = torch.sigmoid(-self.sharpness * prior.sdf(z, self.xyz)).mean()
        return volume, volume.item()

    def update(self, value):
        pass
