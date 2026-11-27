"""Hunyuan3D-2.1 shape prior: 4096 x 64 latent tokens decoded by the ShapeVAE into an occupancy field."""
import torch

# Hunyuan's occupancy logits are turned into a pseudo-SDF: sdf = -SDF_SCALE * logit.
SDF_SCALE = 0.1


class HunyuanPrior:
    latent_shape = (1, 4096, 64)

    def __init__(self, shapes_dir, device, model_path="tencent/Hunyuan3D-2.1", subfolder="hunyuan3d-dit-v2-1",
                 query_bound=0.8, chunk_size=8192, mesh_octree_resolution=256):
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            model_path, subfolder=subfolder, torch_dtype=torch.float16, use_safetensors=False)
        pipeline.to(device)
        self.vae = pipeline.vae.eval().requires_grad_(False)
        self.flow = pipeline.model.eval().requires_grad_(False)
        # The correction uses the unconditional branch of the DiT (no image condition).
        self.uncond = {k: v.to(device, torch.float16) for k, v in pipeline.conditioner.unconditional_embedding(1).items()}
        self.shapes_dir = shapes_dir
        self.device = device
        self.query_bound = query_bound
        self.chunk_size = chunk_size
        self.mesh_octree_resolution = mesh_octree_resolution

    def load_shape(self, shape_id):
        latents = torch.load(self.shapes_dir / shape_id / "latent.pt", map_location="cpu")["latents"]
        return latents.to(self.device, torch.float32)

    def decode(self, z):
        return self.vae.decode((z / self.vae.scale_factor).to(torch.float16))

    def sdf(self, z, xyz):
        """Pseudo-SDF (fp16) at points `xyz` (N, 3) in [-query_bound, query_bound]^3; differentiable w.r.t. `z`."""
        tokens = self.decode(z)
        queries = (xyz / self.query_bound).to(torch.float16)
        logits = torch.cat([
            self.vae.geo_decoder(queries=queries[i:i + self.chunk_size].unsqueeze(0), latents=tokens)
            for i in range(0, len(queries), self.chunk_size)
        ], dim=1)
        return -SDF_SCALE * logits.reshape(-1)

    def velocity(self, x, t):
        """Unconditional DiT velocity at time t (t = 0 noise, t = 1 data)."""
        x = x.to(torch.float16)
        t = torch.full((x.shape[0],), t, device=x.device, dtype=torch.float16)
        return self.flow(x, t, self.uncond, guidance=None).to(torch.float32)

    @torch.no_grad()
    def mesh(self, z):
        """Marching cubes at octree resolution 256, keeping the largest connected component."""
        from hy3dgen.shapegen.pipelines import export_to_trimesh

        try:
            out = self.vae.latents2mesh(self.decode(z), output_type="trimesh", bounds=1.01, mc_level=0.0, num_chunks=20000,
                                        octree_resolution=self.mesh_octree_resolution, mc_algo="mc", enable_pbar=False)
        except (ValueError, RuntimeError):
            return None
        mesh = export_to_trimesh(out)[0]
        parts = mesh.split(only_watertight=False)
        return max(parts, key=lambda m: len(m.faces)) if len(parts) > 1 else mesh
