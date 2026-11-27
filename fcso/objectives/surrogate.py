"""GraphSAGE surface-pressure surrogate trained on OpenFOAM simulations of ShapeNet cars."""
import json

import torch
import torch.nn.functional as F
import torch_geometric.nn as nng
from torch import nn
from torch_geometric.data import Data

# Normalization of the pressure targets of the training set.
PRESSURE_MEAN = -109.462
PRESSURE_STD = 138.3768


class MLP(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.lins = nn.ModuleList([nng.Linear(c_in, c_out) for c_in, c_out in zip(channels[:-1], channels[1:])])

    def forward(self, x):
        x = self.lins[0](x)
        for lin in self.lins[1:]:
            x = lin(x.relu())
        return x


class GraphSAGE(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.n_layers = p["nb_hidden_layers"]
        self.n_layers2 = p["nb_hidden_layers2"]
        self.residual = p["residual"]
        latent = p["latent_size"]
        hidden, hidden2 = p["size_hidden_layers"], p["size_hidden_layers2"]

        self.encoder = MLP([p["encoder_input_size"]] + [p["encoder_hidden_size"]] * p["encoder_hidden_layers"] + [latent])
        self.decoder = MLP([latent] + [p["decoder_hidden_size"]] * p["decoder_hidden_layers"] + [p["decoder_output_size"]])

        self.in_layer = nng.SAGEConv(latent, hidden)
        self.hidden_layers = nn.ModuleList([nng.SAGEConv(hidden, hidden) for _ in range(self.n_layers - 1)])
        if self.n_layers2 > 0:
            self.hidden_inter = nng.Linear(hidden, hidden2)
            self.hidden_layers.append(nng.SAGEConv(hidden, hidden2))
            self.hidden_layers.extend(nng.SAGEConv(hidden2, hidden2) for _ in range(self.n_layers2 - 1))
        self.out_layer = nng.SAGEConv(hidden2 if self.n_layers2 > 0 else hidden, latent)

        widths = [hidden] * self.n_layers + [hidden2] * self.n_layers2
        self.bn = nn.ModuleList([nn.BatchNorm1d(w, track_running_stats=False) for w in widths])

        # Scalar (drag) head: trained jointly but not used for the optimization.
        branch = [nn.Linear(latent, p["scalar_decoder_size"]), nn.ReLU()]
        for _ in range(p["scalar_decoder_layers"] - 1):
            branch += [nn.Linear(p["scalar_decoder_size"], p["scalar_decoder_size"]), nn.ReLU()]
        branch.append(nn.Linear(p["scalar_decoder_size"], p["scalar_decoder_output_size"]))
        self.scalar_branch = nn.Sequential(*branch)

    def forward(self, data):
        """Normalized pressure at every vertex of the graph, shape (n_vertices, 1)."""
        edge_index = data.edge_index.long()
        z = F.relu(self.bn[0](self.in_layer(self.encoder(data.x), edge_index)))
        for n, layer in enumerate(self.hidden_layers):
            z_res = z
            z = F.relu(self.bn[n + 1](layer(z, edge_index)))
            if self.residual:
                z = z + (z_res if z_res.shape[-1] == z.shape[-1] else self.hidden_inter(z_res))
        return self.decoder(self.out_layer(z, edge_index))


def load_surrogate(weights_path, specs_path, device):
    with open(specs_path) as f:
        params = json.load(f)["ModelParameters"]
    model = GraphSAGE(params)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    return model.to(device).eval().requires_grad_(False)


def predict_pressure(model, mesh, verts):
    """Surface pressure (Pa) at the mesh vertices. `verts` carries the gradient; normals do not."""
    normals = torch.tensor(mesh.vertex_normals, dtype=torch.float32, device=verts.device)
    edges = torch.tensor(mesh.edges, device=verts.device)
    data = Data(x=torch.cat([verts, normals], dim=1), edge_index=edges.T)
    return model(data)[..., 0] * PRESSURE_STD + PRESSURE_MEAN
