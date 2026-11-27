"""Run FCSO on every shape of an experiment.

    python scripts/optimize.py --config configs/chair_vecset_volume.yaml [--target-reduction 0.7] [--num-shapes 2]

Writes, for each shape, `<output_dir>/<shape_id>/` with `init.obj`, `optimized.obj` (if the target was reached),
`latent.pt` and `history.json`. Shapes that already have a `history.json` are skipped (use --overwrite to redo them).
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fcso.build import build_corrector, build_objective, build_prior, build_regularizer  # noqa: E402
from fcso.optimizer import optimize_shape  # noqa: E402
from fcso.utils import asset, get_device, load_config, load_json, save_json, set_seed, setup_logging  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--target-reduction", type=float, help="Override the target relative decrease of the objective.")
    parser.add_argument("--seed", type=int, help="Override the random seed of the config.")
    parser.add_argument("--num-shapes", type=int, help="Only optimize the first N shapes (quick test).")
    parser.add_argument("--output-dir", type=Path, help="Override the output directory of the config.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def export_mesh(mesh, path):
    if mesh is None or mesh.is_empty:
        logging.warning(f"  no surface to export for {path}")
        return
    mesh.export(path)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    opt = cfg["optimization"]
    target = opt["target_reduction"] if args.target_reduction is None else args.target_reduction
    seed = cfg["seed"] if args.seed is None else args.seed
    out_dir = args.output_dir or cfg["output_dir"]
    setup_logging(out_dir / "optimize.log")
    logging.info(f"Config {args.config}, target reduction {target:.0%}, seed {seed}, output {out_dir}")
    saved = {k: v for k, v in cfg.items() if k not in ("assets_dir", "output_dir")}
    save_json({**saved, "target_reduction": target, "seed": seed}, out_dir / "config.json")

    device = get_device()
    prior = build_prior(cfg, device)
    objective = build_objective(cfg, device)
    corrector = build_corrector(cfg, prior, device)
    regularizer = build_regularizer(cfg, corrector)

    shape_ids = load_json(asset(cfg, cfg["shapes"]))[:args.num_shapes]
    for i, shape_id in enumerate(shape_ids):
        shape_dir = out_dir / shape_id
        if (shape_dir / "history.json").exists() and not args.overwrite:
            continue
        logging.info(f"[{i + 1}/{len(shape_ids)}] {shape_id}")
        set_seed(seed)
        start = time.time()

        z0 = prior.load_shape(shape_id)
        shape_dir.mkdir(parents=True, exist_ok=True)
        try:
            result = optimize_shape(prior, objective, corrector, regularizer, z0, shape_id, target,
                                    opt["lr"], opt["steps_per_cycle"], opt["max_steps"])
        except RuntimeError as e:  # e.g. the FEM solver diverging; the shape counts as not reaching the target
            logging.error(f"  optimization failed: {e}")
            save_json({"target_reduction": target, "reached_step": None, "error": str(e)}, shape_dir / "history.json")
            continue

        export_mesh(prior.mesh(z0), shape_dir / "init.obj")
        if result.reached_step is not None:
            export_mesh(prior.mesh(result.latent), shape_dir / "optimized.obj")
        torch.save(result.latent.cpu(), shape_dir / "latent.pt")
        save_json({
            "target_reduction": target,
            "reached_step": result.reached_step,
            "objective": result.objective,
            "seconds": time.time() - start,
        }, shape_dir / "history.json")
        status = f"reached at step {result.reached_step}" if result.reached_step is not None else "target not reached"
        logging.info(f"  {status} ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
