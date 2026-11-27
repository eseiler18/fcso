import math

import numpy as np
import torch


class EulerFlowCorrector:
    """Noise the latent to t = 1 - noise_level and integrate the prior's flow back to t = 1 with Euler steps.

    Used for the Phase-2 correction and for the anchor of the gradient phase (`FlowAnchor`).
    """

    def __init__(self, prior, noise_level=0.4, step_size=0.01):
        self.prior = prior
        n_steps = int(math.ceil(noise_level / step_size))
        self.times = np.linspace(1.0 - noise_level, 1.0, n_steps + 1, dtype=np.float32)

    @torch.no_grad()
    def __call__(self, z, objective_value=None):
        t0 = float(self.times[0])
        x = t0 * z + (1.0 - t0) * torch.randn_like(z)
        for t, t_next in zip(self.times[:-1], self.times[1:]):
            x = x + float(t_next - t) * self.prior.velocity(x, float(t))
        return x
