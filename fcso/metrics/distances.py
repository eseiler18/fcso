"""Fréchet distance (Eq. 10) and unbiased kernel distance with a cubic polynomial kernel (Eq. 11)."""
import numpy as np
import torch
from scipy.linalg import sqrtm


def frechet_distance(reference, samples):
    mu_r, sigma_r = reference.mean(0), torch.cov(reference.T)
    mu_s, sigma_s = samples.mean(0), torch.cov(samples.T)
    covmean = sqrtm(sigma_r.numpy().dot(sigma_s.numpy()))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    covmean = torch.from_numpy(covmean).float()
    diff = mu_r - mu_s
    return float(diff.dot(diff) + torch.trace(sigma_r + sigma_s - 2 * covmean))


def kernel_distance(reference, samples):
    d = reference.shape[1]

    def k(a, b):
        return (a @ b.T / d + 1.0) ** 3

    m, n = len(reference), len(samples)
    k_rr, k_ss, k_rs = k(reference, reference), k(samples, samples), k(reference, samples)
    term_r = (k_rr.sum() - k_rr.diagonal().sum()) / (m * (m - 1))
    term_s = (k_ss.sum() - k_ss.diagonal().sum()) / (n * (n - 1))
    return float(term_r + term_s - 2 * k_rs.sum() / (m * n))


def distribution_distances(reference, samples):
    """Both distances between two feature sets of shape (n, d)."""
    reference, samples = reference.float(), samples.float()
    return {"fd": frechet_distance(reference, samples), "kd": kernel_distance(reference, samples)}
