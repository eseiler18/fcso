"""Evaluate the shapes optimized by `scripts/optimize.py` (run in the `fcso` environment for every experiment).

    python scripts/evaluate.py --config configs/chair_vecset_volume.yaml

Only shapes that reached the target reduction are evaluated, as in the paper: Fréchet and kernel distances to the
reference features (InceptionV3 / DINOv2 on 8 renderings, OpenShape on points).
Writes `<output_dir>/metrics.json`.
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fcso.metrics.distances import distribution_distances  # noqa: E402
from fcso.metrics.features import FeatureExtractor  # noqa: E402
from fcso.utils import asset, get_device, load_config, load_json, save_json, set_seed, setup_logging  # noqa: E402

BACKBONES = {"inception": "inceptionv3", "dino": "dinov2_vits14", "openshape": "openshape"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", type=Path, help="Override the output directory of the config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = args.output_dir or cfg["output_dir"]
    setup_logging(out_dir / "evaluate.log")
    set_seed(cfg["seed"])
    device = get_device()
    ev = cfg["evaluation"]

    shape_ids = [s for s in load_json(asset(cfg, cfg["shapes"])) if (out_dir / s / "history.json").exists()]
    reached = [s for s in shape_ids if (out_dir / s / "optimized.obj").exists()]
    logging.info(f"{len(reached)}/{len(shape_ids)} optimized shapes reached the target")

    extractor = FeatureExtractor(device, ev["render"])
    features = {k: [] for k in BACKBONES}
    for shape_id in reached:
        optimized = trimesh.load(out_dir / shape_id / "optimized.obj", force="mesh")
        for k, v in extractor(optimized).items():
            features[k].append(v)

    metrics = {"num_shapes": len(shape_ids), "num_reached": len(reached)}
    if len(reached) > 1:
        for k, name in BACKBONES.items():
            reference = torch.from_numpy(np.load(asset(cfg, f"{ev['reference_features']}/{name}.npy"))).float()
            samples = torch.stack(features[k])
            metrics[k] = distribution_distances(reference.reshape(-1, reference.shape[-1]), samples.reshape(-1, samples.shape[-1]))
    save_json(metrics, out_dir / "metrics.json")
    logging.info(metrics)


if __name__ == "__main__":
    main()
