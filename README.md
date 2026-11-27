# Flow-Corrected Shape Optimization: Taming Manifold Drift in High-Dimensional 3D Models

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-blue.svg)](https://neurips.cc/)
[![Paper](https://img.shields.io/badge/arXiv-Paper-red.svg)](https://arxiv.org/abs/2608.07199)
[![Project Page](https://img.shields.io/badge/Project-Page-green.svg)](https://eseiler18.github.io/projects/fcso/)

This repository contains the official PyTorch implementation and benchmarks for the paper:

> **Flow-Corrected Shape Optimization: Taming Manifold Drift in High-Dimensional 3D Models**  
> Emilien Seiler, Nicolas Talabot, Federico Stella, Yingxuan You, Pascal Fua  
> *CVLab, EPFL*  
> **NeurIPS 2026**

It reproduces the shape optimization experiments of the paper with FCSO: chair volume minimization (DeepSDF and
3DShape2VecSet), car drag minimization (3DShape2VecSet) and compliance minimization of bicycles and chairs in the
latent space of Hunyuan3D-2.1.

---

## Abstract

Optimizing 3D shapes within the latent spaces of deep generative models is fundamental to computer assisted engineering, yet remains prone to a critical failure mode we term manifold drift: the tendency of gradient-based optimization to move latent vectors away from the manifold of valid shapes. This problem is exacerbated in state-of-the-art 3D shape generative models that operate in increasingly high-dimensional latent spaces where valid shapes occupy a vanishingly small fraction of the full space. Existing mitigation strategies, including latent regularization and flow-matching approaches, either sacrifice expressiveness, demand a difficult trade-off between objective guidance and generative fidelity that remains prone to manifold drift, or are computationally infeasible to scale to modern, large-capacity 3D shape models. We introduce a novel optimizer-corrector framework that alternates between gradient steps for objective minimization and guided flow matching to drive the latent state back to the valid shape manifold. By decoupling objective minimization from flow-based correction, optimizing freely and correcting strictly, this alternating design avoids inherent trade-offs, preserving geometric validity without sacrificing expressiveness while remaining computationally feasible on modern 3D shape models. We demonstrate its effectiveness across generative priors of varying complexity, from simple vector latent spaces to large-scale architectures across a variety of downstream optimization tasks, including aerodynamic drag reduction and object compliance optimization.

## Method in short

FCSO alternates two phases on the latent code `z` of a shape (Algorithm 1 of the paper):

1. **Optimize**: `M` Adam steps on the objective (volume, drag, compliance).
2. **Correct**: noise `z` to the flow time `t_start` and integrate the flow-matching ODE of the generative prior
   back to `t = 1`, which brings `z` back onto the manifold of valid shapes.

The optimization stops as soon as the objective has decreased by the target reduction; the latent at that step is
the result. The loop is in [`fcso/optimizer.py`](fcso/optimizer.py).

## Repository structure

```
configs/              one YAML file per experiment (all paths and hyperparameters)
fcso/                 the package
  optimizer.py        the FCSO loop
  priors/             DeepSDF and 3DShape2VecSet decoders, Hunyuan3D-2.1 wrapper
  flows/              flow correctors
  objectives/         volume, drag (GraphSAGE surrogate), compliance (FEM)
  metrics/            renderings, feature extractors (InceptionV3, DINOv2, OpenShape), FD / KD
scripts/
  optimize.py         run FCSO on every shape of an experiment
  evaluate.py         Fréchet / kernel distances of the optimized shapes
  verify_assets.py    check the downloaded assets against their SHA-256
  dev/                maintainer script used to build the assets
environment/          setup script and pinned requirements of the two environments
assets/               downloaded data and checkpoints (not in git, see assets/MANIFEST.md)
```

## Installation

Requirements: Linux, Python 3.10, an NVIDIA GPU with a driver compatible with CUDA 11.8. We used an NVIDIA V100
32GB for the ShapeNet experiments and an A100 40GB for the Hunyuan3D experiments.

Two virtual environments are needed, because Hunyuan3D-2.1 and PyTorch3D require different PyTorch versions:

```bash
bash environment/setup.sh fcso      # .venv-fcso:    ShapeNet experiments, and evaluation of all experiments
bash environment/setup.sh hunyuan   # .venv-hunyuan: optimization of the Hunyuan3D experiments
```

| Environment | PyTorch | Main dependencies |
|---|---|---|
| `fcso` | 2.0.0 (cu118) | PyTorch3D 0.7.3, torch_geometric, trimesh |
| `hunyuan` | 2.4.0 (cu118) | Hunyuan3D-2.1 (`Tencent/Hunyuan3D-2@f8db630`), torch-fem (`clementjambon/torch-fem@7549325`), CuPy |

The `hunyuan` environment also needs the system libraries libGL and GLib
(Debian/Ubuntu: `apt-get install libgl1 libglib2.0-0`).

## Assets

Download the assets (1.4 GB) from [Hugging Face](https://huggingface.co/datasets/eseiler18/fcso-assets) into
`assets/`, then check them:

```bash
.venv-fcso/bin/hf download eseiler18/fcso-assets --repo-type dataset --revision 96a939fbd51b4a306d9ae76e64922c80d12f01a6 --local-dir assets
.venv-fcso/bin/python scripts/verify_assets.py   # every file of assets/MANIFEST.md, with its SHA-256
```

They contain, for each experiment: the list of optimized shapes, their initial
latent codes, the checkpoints of the priors and flow models, the drag surrogate, the forces applied to the
Hunyuan3D shapes and the reference features used by the metrics. [`assets/MANIFEST.md`](assets/MANIFEST.md) lists
every file with its size, checksum and provenance. The meshes of ShapeNet, ABO and BIKED are not redistributed.

The following weights are downloaded automatically at the first run:

- Hunyuan3D-2.1 (`tencent/Hunyuan3D-2.1` on Hugging Face, about 8 GB). To use a local copy of that repository
  instead, set `HUNYUAN3D_PATH=/path/to/Hunyuan3D-2.1`;
- the feature extractors of the metrics: InceptionV3 (torchvision), DINOv2 ViT-S/14 (torch.hub) and OpenShape
  PointBERT (Hugging Face).

## Experiments

| Experiment | Paper | Config | Shapes | Target | Optimization env |
|---|---|---|---|---|---|
| Chair volume, DeepSDF | Tab. 1 | `chair_deepsdf_volume` | 100 | 70% | `fcso` |
| Chair volume, 3DShape2VecSet | Tab. 1 | `chair_vecset_volume` | 100 | 70% | `fcso` |
| Car drag, 3DShape2VecSet | Tab. 2 | `car_vecset_drag_10` | 100 | 10% | `fcso` |
| Car drag, 3DShape2VecSet | Tab. 2 | `car_vecset_drag_30` | 100 | 30% | `fcso` |
| Bicycle compliance, Hunyuan3D-2.1 | Tab. 3 | `hunyuan_biked` | 40 | 85% | `hunyuan` |
| Chair compliance (ABO), Hunyuan3D-2.1 | Tab. 3 | `hunyuan_chair_abo` | 47 | 65% | `hunyuan` |

Each experiment is one optimization followed by one evaluation. For example, for the 3DShape2VecSet chairs:

```bash
.venv-fcso/bin/python scripts/optimize.py --config configs/chair_vecset_volume.yaml
.venv-fcso/bin/python scripts/evaluate.py --config configs/chair_vecset_volume.yaml
```

For the Hunyuan3D experiments, the optimization runs in the `hunyuan` environment and the evaluation in `fcso`:

```bash
.venv-hunyuan/bin/python scripts/optimize.py --config configs/hunyuan_biked.yaml
.venv-fcso/bin/python scripts/evaluate.py --config configs/hunyuan_biked.yaml
```

Useful options of `optimize.py`:

- `--num-shapes 2`: only the first shapes, for a quick test;
- `--target-reduction 0.5`: another target reduction;
- `--seed 1`: another random seed (default: `seed` of the config, 0);
- `--output-dir`: another output folder (default: `outputs/<config name>`);
- `--overwrite`: shapes that already have a `history.json` are skipped otherwise, so an interrupted run resumes.

### Outputs

`optimize.py` writes, for each shape, `outputs/<experiment>/<shape id>/` with `init.obj`, `optimized.obj` (if the
target was reached), the final `latent.pt` and `history.json` (objective at every step, step at which the target
was reached). `evaluate.py` writes `outputs/<experiment>/metrics.json`.

## Results

Metrics are computed, as in the paper, on the shapes that reached the target: Fréchet (FD) and kernel (KD)
distances between the optimized shapes and the reference shapes of the dataset, on InceptionV3 and DINOv2
features of 8 renderings and on OpenShape features of point clouds. Mean ± standard deviation over 3 runs with seeds
0, 1 and 2 (`--seed`), scaled as in the paper:

| Experiment | FD<sub>incep</sub> | KD<sub>incep</sub> | FD<sub>dino</sub> | KD<sub>dino</sub> | FD<sub>point</sub> | KD<sub>point</sub> |
|---|---|---|---|---|---|---|
| Chair volume, DeepSDF | 36.65 ± 2.15 | 7.00 ± 0.42 | 272.51 ± 5.97 | 12.81 ± 0.62 | 2.35 ± 0.08 | 2.43 ± 0.33 |
| Chair volume, 3DShape2VecSet | 30.94 ± 0.28 | 4.63 ± 0.26 | 209.10 ± 5.16 | 9.42 ± 0.95 | 2.01 ± 0.06 | 1.48 ± 0.16 |
| Car drag 10% | 63.02 ± 0.68 | 35.35 ± 0.74 | 53.19 ± 0.50 | 40.76 ± 0.29 | 11.84 ± 0.07 | 14.79 ± 0.10 |
| Car drag 30% | 88.83 ± 1.04 | 56.34 ± 0.88 | 69.35 ± 0.67 | 53.04 ± 0.57 | 19.63 ± 0.26 | 46.83 ± 2.61 |
| Bicycle compliance 85% | 21.14 ± 0.87 | 0.78 ± 0.29 | 89.87 ± 5.59 | 0.66 ± 0.13 | 12.86 ± 1.15 | 0.46 ± 0.73 |
| Chair compliance (ABO) 65% | 41.60 ± 0.70 | 9.39 ± 0.47 | 284.21 ± 4.65 | 16.49 ± 0.47 | 23.53 ± 0.28 | 4.96 ± 0.46 |

Scaling: chairs (Tab. 1) KD<sub>incep</sub> ×10³, FD<sub>point</sub> ×10, KD<sub>point</sub> ×10⁴; cars
(Tab. 2) KD<sub>incep</sub> ×10³, FD<sub>dino</sub> ×10⁻¹, FD<sub>point</sub> ×10², KD<sub>point</sub> ×10⁵;
Hunyuan3D (Tab. 3) KD<sub>incep</sub> ×10³, FD<sub>point</sub> ×10², KD<sub>point</sub> ×10⁵.

## Acknowledgements

This code builds on [DeepSDF](https://github.com/facebookresearch/DeepSDF),
[3DShape2VecSet](https://github.com/1zb/3DShape2VecSet), [Hunyuan3D](https://github.com/Tencent/Hunyuan3D-2),
PhysiOpt (Zhan et al., SIGGRAPH Asia 2025) and [torch-fem](https://github.com/meyer-nils/torch-fem). The OpenShape PointBERT
model in `fcso/metrics/openshape/` comes from [OpenShape](https://github.com/Colin97/OpenShape_code) (MIT license).
The assets are derived from [ShapeNet](https://shapenet.org/), [ABO](https://amazon-berkeley-objects.s3.amazonaws.com/index.html)
and [BIKED](https://decode.mit.edu/projects/biked/); their use is subject to the terms of these datasets.

## Citation

If you find this work or method useful for your research, please consider citing:

```bibtex
@misc{seiler2026flowcorrectedshapeoptimizationtaming,
      title={Flow-Corrected Shape Optimization: Taming Manifold Drift in High-Dimensional 3D Models}, 
      author={Emilien Seiler and Nicolas Talabot and Yingxuan You and Federico Stella and Pascal Fua},
      year={2026},
      eprint={2608.07199},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2608.07199}, 
}
```
