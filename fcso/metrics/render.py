"""PyTorch3D renderings of white meshes, used for the image features."""
import math
import warnings

import numpy as np
import torch
from pytorch3d.renderer import (FoVPerspectiveCameras, MeshRasterizer, MeshRenderer, PointLights, RasterizationSettings,
                                SoftPhongShader, TexturesVertex, look_at_view_transform)
from pytorch3d.structures import Meshes

DEFAULT_LIGHT = (4.0, 2.0, 2.0)


def render(meshes, eyes, lights, size, device):
    """Render each trimesh from the matching eye looking at the origin. Returns (N, size, size, 3) in [0, 1]."""
    images = torch.ones((len(meshes), size, size, 4))
    keep = [i for i, m in enumerate(meshes) if not m.is_empty]
    if keep:
        verts = [torch.tensor(meshes[i].vertices, dtype=torch.float32, device=device) for i in keep]
        faces = [torch.tensor(meshes[i].faces, dtype=torch.float32, device=device) for i in keep]
        p3d = Meshes(verts, faces, textures=TexturesVertex(verts_features=[torch.ones_like(v) for v in verts]))
        R, T = look_at_view_transform(eye=tuple(eyes), at=((0.0, 0.0, 0.0),) * len(eyes), up=((0.0, 1.0, 0.0),) * len(eyes))
        cameras = FoVPerspectiveCameras(device=device, R=R, T=T)
        renderer = MeshRenderer(
            rasterizer=MeshRasterizer(cameras=cameras, raster_settings=RasterizationSettings(image_size=size, blur_radius=0.0, faces_per_pixel=1)),
            shader=SoftPhongShader(device=device, cameras=cameras, lights=PointLights(device=device, location=tuple(lights))),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            images[keep] = renderer(p3d).cpu()
    return images[..., :3].clamp(0.0, 1.0).numpy()


def orbit_position(azimuth_deg, elevation_deg, distance):
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return (distance * math.cos(el) * math.sin(az), distance * math.sin(el), distance * math.cos(el) * math.cos(az))


def framing_distance(mesh, fov_deg=60.0, margin=1.05):
    """Camera distance at which the bounding sphere of the mesh fills the field of view."""
    center = (mesh.vertices.min(0) + mesh.vertices.max(0)) / 2
    radius = np.linalg.norm(mesh.vertices - center, axis=1).max()
    return radius / np.sin(np.radians(fov_deg) / 2) * margin


def render_views(mesh, device, num_views=8, elevation=30.0, distance=2.1, size=299, light="base"):
    """`num_views` renderings at evenly spaced azimuths. `distance=None` frames the mesh automatically.

    light="base": one fixed point light; light="physiopt": one light per view, offset from the camera.
    """
    if distance is None:
        distance = framing_distance(mesh)
    azimuths = [360.0 / num_views * i for i in range(num_views)]
    eyes = [orbit_position(a, elevation, distance) for a in azimuths]
    if light == "base":
        lights = [DEFAULT_LIGHT]
    else:
        lights = [orbit_position(a + 20.0, elevation + 15.0, distance) for a in azimuths]
    return render([mesh] * num_views, eyes, lights, size, device)
