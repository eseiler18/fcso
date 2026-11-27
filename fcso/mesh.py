"""Signed-distance grids and mesh extraction for the ShapeNet priors (shapes live in [-1, 1]^3)."""
import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes


def make_grid(resolution, device=None):
    """Regular grid of `resolution`^3 points in [-1, 1]^3, shape (N, N, N, 3), 'ij' ordering."""
    lin = torch.linspace(-1.0, 1.0, resolution, device=device)
    return torch.stack(torch.meshgrid(lin, lin, lin, indexing="ij"), dim=-1)


def sdf_to_mesh(sdf_grid):
    """Marching cubes at level 0 on a grid sampled with `make_grid`. Returns an empty mesh if there is no surface."""
    sdf_grid = sdf_grid.detach().cpu().numpy() if torch.is_tensor(sdf_grid) else sdf_grid
    voxel_size = 2.0 / (sdf_grid.shape[0] - 1)
    try:
        verts, faces, _, _ = marching_cubes(sdf_grid, level=0.0, spacing=[voxel_size] * 3, gradient_direction="descent")
        verts -= 1.0
    except ValueError:
        verts, faces = None, None
    return trimesh.Trimesh(verts, faces, process=True)


@torch.no_grad()
def sdf_on_points(sdf_fn, xyz, max_batch=32**3):
    xyz = xyz.reshape(-1, 3)
    return torch.cat([sdf_fn(xyz[i:i + max_batch]) for i in range(0, len(xyz), max_batch)])


@torch.no_grad()
def extract_mesh(sdf_fn, resolution, device):
    """Mesh the zero level set of `sdf_fn` (points (N, 3) -> sdf (N,)) on a dense grid."""
    grid = make_grid(resolution, device=device)
    return sdf_to_mesh(sdf_on_points(sdf_fn, grid).view(resolution, resolution, resolution))


class SdfGridFiller:
    """Coarse-to-fine SDF grid evaluation: only cells close to the surface are refined.

    Starts at resolution 32 and doubles up to `n_max`; far-from-surface values are copied to the
    finer cells they cover. Adapted from Benoit Guillard.
    """

    def __init__(self, n_max, device):
        self.n_max = n_max
        self.device = device
        self.xyz = make_grid(n_max).reshape(-1, 3).to(device)
        self.levels = [32 * 2**i for i in range(int(np.log2(n_max) - 4))]

        empty = torch.zeros((n_max, n_max, n_max), dtype=torch.bool)
        self.coarse_masks, self.new_masks, self.blocks = {}, {}, {}
        for i, n in enumerate(self.levels):
            step = n_max // n
            coarse = empty.clone()
            coarse[::step, ::step, ::step] = True
            coarse = coarse.reshape(-1)
            self.coarse_masks[i] = coarse.to(device)

            # Fine-grid indices covered by each coarse point.
            block = empty.clone()
            block[:step, :step, :step] = True
            block = block.reshape(-1)
            self.blocks[i] = (torch.where(coarse)[0].reshape(-1, 1) + torch.where(block)[0].reshape(1, -1)).to(device)

            # Points of this level that were not queried at the previous one.
            if i > 0:
                new = coarse.clone()
                new[self.coarse_masks[i - 1].cpu()] = False
                self.new_masks[i] = new.to(device)

    @torch.no_grad()
    def fill(self, sdf_fn):
        sdf = torch.zeros(len(self.xyz), device=self.device)
        near_surface, level_blocks = {}, {}
        for level, n in enumerate(self.levels):
            if level == 0:
                coarse = self.coarse_masks[0]
                blocks = self.blocks[0].clone()
                query = coarse
            else:
                coarse = self.coarse_masks[level].clone()
                query = self.new_masks[level].clone()
                for prev in range(level):
                    far = level_blocks[prev][~near_surface[prev]]
                    coarse[far] = False
                    query[far] = False
                blocks = self.blocks[level]
                if n < self.n_max:
                    blocks = blocks[coarse[self.coarse_masks[level]]]
            level_blocks[level] = blocks

            sdf[query] = sdf_on_points(sdf_fn, self.xyz[query])

            if n < self.n_max:
                close = torch.abs(sdf[coarse]) < 1.5 * 1.7 * (2.0 / n)
                near_surface[level] = close
                sdf[blocks[~close]] = sdf[coarse][~close].unsqueeze(-1)
        return sdf.reshape(self.n_max, self.n_max, self.n_max)

    def mesh(self, sdf_fn):
        return sdf_to_mesh(self.fill(sdf_fn))
