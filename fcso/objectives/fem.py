"""Static linear-elastic FEM on a sparse hexahedral grid, built on torch-fem 0.3.4.

Adapted from PhysiOpt's `SolidGrid` (itself adapted from torch-fem): one Newton-Raphson iteration
(the problem is linear) with self-weight.
"""
import torch
from torchfem.base import FEM
from torchfem.elements import Hexa1
from torchfem.materials import IsotropicElasticity3D
from torchfem.sparse import sparse_solve

GRAVITY = 9.81


def hex_grid(res, bound, device):
    """Nodes (res^3, 3) of a regular grid of [-bound, bound]^3 and its (res-1)^3 hexahedra (8 node indices each)."""
    lin = torch.linspace(-bound, bound, res, device=device)
    nodes = torch.stack(torch.meshgrid(lin, lin, lin, indexing="ij"), dim=-1).reshape(-1, 3)
    i, j, k = torch.meshgrid(*[torch.arange(res - 1, device=device)] * 3, indexing="ij")
    n0 = i * res * res + j * res + k
    n1 = n0 + res * res
    n2 = n1 + res
    n3 = n0 + res
    elements = torch.stack([n0, n1, n2, n3, n0 + 1, n1 + 1, n2 + 1, n3 + 1], dim=-1).reshape(-1, 8)
    return nodes, elements


class SolidGrid(FEM):
    def __init__(self, nodes, elements, material):
        super().__init__(nodes, elements, material)
        self.etype = Hexa1()
        self.n_strains = 6
        self.n_int = len(self.etype.iweights())
        self.ext_strain = torch.zeros(self.n_elem, self.n_strains, device=nodes.device)

    def D(self, B, nodes):
        zeros = torch.zeros(self.n_elem, self.etype.nodes, device=nodes.device)
        shape = [self.n_elem, -1]
        rows = [
            [B[:, 0, :], zeros, zeros],
            [zeros, B[:, 1, :], zeros],
            [zeros, zeros, B[:, 2, :]],
            [zeros, B[:, 2, :], B[:, 1, :]],
            [B[:, 2, :], zeros, B[:, 0, :]],
            [B[:, 1, :], B[:, 0, :], zeros],
        ]
        return torch.stack([torch.stack(r, dim=-1).reshape(shape) for r in rows], dim=1)

    def compute_k(self, detJ, DCD):
        return torch.einsum("j,jkl->jkl", detJ, DCD)

    def compute_f(self, detJ, D, S):
        return torch.einsum("j,jkl,jk->jl", detJ, D, S)

    def k0(self):
        """Element stiffness matrices at zero strain, shape (n_elem, 24, 24)."""
        e = torch.zeros(2, self.n_int, self.n_elem, self.n_strains, device=self.device)
        s = torch.zeros_like(e)
        a = torch.zeros(2, self.n_int, self.n_elem, self.material.n_state, device=self.device)
        self.K = torch.empty(0, device=self.device)
        k, _, _ = self.integrate(e, s, a, 1, torch.zeros_like(self.nodes), torch.zeros(self.n_elem, self.n_strains, device=self.device))
        return k

    def integrate(self, eps, sig, sta, n, du, de0):
        nodes = self.nodes[self.elements, :]
        du = du.reshape((-1, self.n_dim))[self.elements, :].reshape(self.n_elem, -1)
        n_dof = self.n_dim * self.etype.nodes
        f = torch.zeros(self.n_elem, n_dof, device=self.device)
        f_gravity = torch.zeros(self.n_elem, n_dof, device=self.device)
        k = torch.zeros((self.n_elem, n_dof, n_dof), device=self.device)
        down = torch.tensor([0.0, -1.0, 0.0], device=self.device).repeat(self.etype.nodes)[None]

        for i, (w, xi) in enumerate(zip(self.etype.iweights(), self.etype.ipoints())):
            b = self.etype.B(xi).to(self.device)
            J = torch.einsum("jk,mkl->mjl", b, nodes)
            detJ = torch.linalg.det(J)
            if torch.any(detJ <= 0.0):
                raise RuntimeError("Negative Jacobian. Check element numbering.")
            B = torch.einsum("jkl,lm->jkm", torch.linalg.inv(J), b)
            D = self.D(B, nodes)

            de = torch.einsum("jkl,jl->jk", D, du) - de0
            eps[n, i], sig[n, i], sta[n, i], ddsdde = self.material.step(de, eps[n - 1, i], sig[n - 1, i], sta[n - 1, i])
            f += w * self.compute_f(detJ, D, sig[n, i].clone())
            k += w * self.compute_k(detJ, torch.einsum("jkl,jlm,jkn->jmn", ddsdde, D, D))
            f_gravity += w * self.material.rho[:, None] * GRAVITY * down * detJ[:, None]
        return k, f, f_gravity

    def solve(self, stol=1e-8):
        """Displacements (n_nodes, 3) under `self.forces` + self-weight, with `self.constraints` fixed."""
        con = torch.nonzero(self.constraints.ravel(), as_tuple=False).ravel()
        eps = torch.zeros(2, self.n_int, self.n_elem, self.n_strains, device=self.device)
        sig = torch.zeros_like(eps)
        sta = torch.zeros(2, self.n_int, self.n_elem, self.material.n_state, device=self.device)
        du = torch.zeros_like(self.nodes).ravel()
        f_ext = self.forces.ravel()
        du_fixed = self.displacements.clone().ravel()

        # One Newton step from u = 0, then re-integrate at the solution (kept as in the reference code).
        self.K = torch.empty(0)
        for it in range(2):
            du[con] = du_fixed[con]
            k, f_int, f_gravity = self.integrate(eps, sig, sta, 1, du, self.ext_strain)
            if self.K.numel() == 0:
                self.K = self.assemble_stiffness(k, con)
            residual = self.assemble_force(f_int) - f_ext - self.assemble_force(f_gravity)
            residual[con] = 0.0
            if it == 0:
                du -= sparse_solve(self.K, residual, stol)
        return du.reshape((-1, self.n_dim))


def element_strain_energy(nodes, elements, density, fixed, forces, youngs_modulus, poisson_ratio, mass_density, penalty=1.0):
    """Per-element strain energy u_e^T K0_e u_e of the SIMP-scaled solid, divided back by density^p."""
    material = IsotropicElasticity3D(E=youngs_modulus, nu=poisson_ratio, rho=mass_density).vectorize(len(elements))
    material.C *= density[:, None, None] ** penalty
    solid = SolidGrid(nodes, elements, material)
    solid.constraints[fixed, :] = True
    solid.forces = forces
    u = solid.solve()
    u_e = u[elements].reshape(len(elements), -1)
    energy = torch.einsum("...i,...ij,...j", u_e, solid.k0(), u_e)
    return energy / torch.clamp(density**penalty, min=1e-6, max=1.0)
