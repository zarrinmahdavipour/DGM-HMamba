# DGM-HMamba

**Hierarchical dual-path Mamba with semantically anchored prototype evolution for
cross-domain hyperspectral image classification under episodic meta-learning**

Zarrin Mahdavipour, Ling Hu, Abdolraheem Khader, Liang Xiao
(Nanjing University of Science and Technology)

---

## Overview

DGM-HMamba is a framework for cross-domain hyperspectral image classification
(HISC) under an episodic meta-learning protocol. It combines three components:

1. **HDPM** — a hierarchical dual-path Mamba encoder that runs parallel spectral
and spatial selective-state-space scans in a three-level hierarchy, fused by
patch-bounded cross-path attention (CPI). An operation-count analysis shows
CPI accounts for only ~0.13% of the encoder cost.
2. **DSSPE** — a prototype-evolution operator that refines class prototypes over
several steps by fusing momentum stabilization, non-negative graph-Laplacian
diffusion, and class-name semantic anchors (GloVe), with graph-contrastive
regularization.
3. **DADGE** (optional) — a domain-adversarially conditioned diffusion branch
whose predicted noise maps modulate every selective scan through block-specific
scale-and-shift parameters.

All quantitative results in the paper are obtained from a lightweight reference
instantiation (0.5M trainable parameters, diffusion branch disabled) evaluated
under a controlled protocol with spatially independent block-split pools,
recorded split fingerprints, and released per-run artifacts.

## Main results (released configuration, IP -> Pavia University)

| Setting | 5-way 1-shot OA | 5-way 5-shot OA |
| --- | --- | --- |
| Verified multi-seed (10 checkpoints) | 87.4 +/- 1.4 % | 91.6 +/- 1.5 % |

- The released checkpoint `s5_m42` reproduces its published numbers exactly
(5-shot OA 91.39, identical split fingerprint).
- Controlled anchor study (split seed 5, model seed 42): class-name anchors
improve map OA by **+5.8** on IP->PU and **+3.8** on SA->PU, but **degrade**
performance on IP->Salinas, where several class names are near-duplicates
(four romaine-lettuce growth weeks share cosine 0.996 in GloVe).

## New controlled experiments (Dec 2026)

### Three-seed factorial attribution (`factorial-kshot-v1`)

Crossing the two semantic factors (Stage-1 semantic loss `L_sem` and the anchor
term of the prototype update) on IP->PU and IP->SA, three model seeds per cell
(42, 7, 123; map OA, %):

| Cell | IP->PU | IP->SA |
| --- | --- | --- |
| none (both off) | 80.24 +/- 3.37 | 76.21 +/- 0.37 |
| C1: `L_sem` only | 77.18 +/- 6.49 | 77.19 +/- 3.79 |
| C2: anchors only | 80.70 +/- 3.56 | 76.11 +/- 0.68 |
| Full (both on) | **82.83 +/- 4.91** | 74.61 +/- 1.76 |

Paired per-seed differences (Full - none) on IP->PU: +4.8, +5.0, -2.0. The mean
favors the full configuration but the attribution is **not settled**; the
factorial is reported as diagnostic evidence (see the paper, Section 4.7).

### Label-budget probe (`factorial-kshot-v1`)

How much target supervision is needed? (IP->PU, seeds 42/123, identical test
protocol; condition B uses a re-generated split, disclosed in the paper.)

| Condition | Train labels | OA5 | map OA |
| --- | --- | --- | --- |
| A: no episodic meta-training | 0 | 54.93 +/- 2.63 | 20.31 +/- 3.96 |
| B: reduced meta-train pool | 4,827 | 89.25 +/- 0.68 | 69.74 +/- 1.52 |
| C: full protocol | 11,289 | **91.64 +/- 1.41** | **82.83 +/- 4.91** |

Episode classification saturates with ~43% of the label budget; dense scene
prediction remains the label-hungry component.

### Cross-method comparison under the released protocol

All methods use the identical IP->PU block split (seed 5, fingerprint
`1bfe399f4c8db9ad`), the same 11,289-px meta-train pool, and the same 20,509-px
meta-test region (`sgpl-rerun-v1` and the DCFSL/Gia-CFSL/MiM re-run logs).

| Method | map OA | AA | kappa |
| --- | --- | --- | --- |
| Gia-CFSL (single run) | 88.26 | — | — |
| DCFSL (single run) | 85.90 | 89.48 | 0.819 |
| **DGM-HMamba (ours)** | **82.83** (79.51–88.34) | 87.3 | — |
| SGPL (three seeds) | 68.78 (65.97–71.77) | 64.06 | 0.600 |
| DCFSL, native 5-shot (45 px) | 63.03 | 71.06 | 0.531 |
| MiM, single-scene (3,921 px) | 76.97 | 87.04 | 0.714 |

We make **no superiority claim**: the three episodic CDFSL methods are
statistically indistinguishable at this sample size. The decisive resource is
the labeled meta-train pool, not the episode learner.

## Repository structure

```javascript
DGM-HMamba/
├── scripts/
│   └── demo_real.py          # single entry point: train + evaluate + map
├── data/                     # scenes (see Datasets below)
├── runs/                     # per-run outputs: demo_summary.json, split.json,
│                             # demo_maps.png, demo_curves.png, model_final.pt
└── ...
```

Every run writes a `demo_summary.json` (episodic + full-scene metrics) and a
`split.json` containing the split fingerprint, pool sizes, class counts, and
leakage checks (`windows_disjoint`, `leakage`).

## Installation

- Python 3.9+, PyTorch >= 1.13 (2.x works; the verified runs use the Kaggle
PyTorch 2.x image), `numpy`, `scipy`, `h5py`, `scikit-learn`, `matplotlib`.

```bash
git clone https://github.com/zarrinmahdavipour/DGM-HMamba.git
cd DGM-HMamba
pip install torch numpy scipy h5py scikit-learn matplotlib
```

## Datasets

The experiments use four public benchmark scenes:

| Scene | Sensor | Size (px) | Bands | Classes |
| --- | --- | --- | --- | --- |
| Indian Pines (IP) | AVIRIS | 145x145 | 200 | 16 |
| Pavia University (PU) | ROSIS | 610x340 | 103 | 9 |
| Salinas (SA) | AVIRIS | 512x217 | 204 | 16 |
| Houston 2013 (HU) | CASI-1500 | 349x1905 | 144 | 15 |

Place `*_corrected.mat` / `*_gt.mat` (or `PaviaU.mat` / `PaviaU_gt.mat`) under
`data/<SceneName>/`. The Houston scene was released through the 2013 IEEE GRSS
Data Fusion Contest.

## Usage

Single run (source -> target, verified preset):

```bash
python scripts/demo_real.py \
    --data-root data \
    --source indian_pines --target pavia_u \
    --preset verified \
    --seed 42 \
    --output-dir runs/ip2pu_s42
```

Relevant options: `--grad-checkpoint` (memory), `--map-batch 128`,
`--anchor-init {glove,none,feature}`, `--class-embeddings` (enables `L_sem` and
the anchor term together), `--lambda-sem`, `--stage2-steps`,
`--support-free`, `--split-only` (write the split without training).

Outputs per run: `demo_summary.json`, `split.json` (+ fingerprint),
`split_coords.npz` (per-pool pixel coordinates), `demo_maps.png`,
`demo_curves.png`, `model_final.pt`.

Controlled-split fingerprints used in the paper (split seed 5):

- IP->PU: `1bfe399f4c8db9ad`
- IP->SA: `94bc861fe42a444e`
- SA->PU: same PaviaU meta-train/meta-test regions as IP->PU
- IP->HU: block size 16, minimums (20, 10, 40); Salinas: block size 32,
minimums (30, 10, 50)

Random seeds: the ten verified checkpoints use model seeds
`42, 123, 456, 789, 1024, 2048, 3141, 4096, 7777, 9999`; controlled comparisons
fix split seed 5 and vary model seeds (42, 7, 123).

## Releases

| Tag | Content |
| --- | --- |
| `verified-ip2pu-v1` | ten verified checkpoints (multi-seed evaluation) |
| `kaggle-ip2pu-v1` | per-run evaluation logs of the verified protocol |
| `kaggle-t3-ip2sa-v1` | five-model-seed ensemble on IP->Salinas |
| `kaggle-factorial-v1` | two-seed factorial cells (seeds 42, 7) |
| `factorial-kshot-v1` | three-seed factorial (12 runs), label-budget probe, manuscript figures |
| `sgpl-rerun-v1` | SGPL (ESWA 2025) re-run under the released protocol, three seeds |

## Reproducibility notes

- The spatially independent block-split generator is deterministic given the
split seed; every `split.json` records `index_fingerprint`, pool sizes,
per-class counts, and pixel-leakage checks (`windows_disjoint`,
`leakage.*` all zero).
- The selective-scan CUDA kernels are non-deterministic: identical reruns vary
by up to +/-1.2 OA (episodic) and +/-4–5 map OA (full scene). Reported +/- values
are across independently trained checkpoints.
- The SGPL re-run (`sgpl-rerun-v1`) uses the authors' code and pretrained
weights with only the data pointers changed; identical reruns vary by up to
+/-8 OA from the same non-determinism plus the 5-sample support rule.

## Scope and limitations

- All accuracy claims refer to the released 0.5M-parameter reference
instantiation with the diffusion branch disabled; the nominal larger widths
(256/512/1024, two blocks per level) are described but **not evaluated**.
- The protocol is episodic meta-learning with a substantial labeled target
meta-train pool (clearly distinguished from pure K-shot adaptation); the
label-budget probe above quantifies this.
- Class-name anchors help on taxonomies with distinct class names and can hurt
on near-duplicate taxonomies (e.g., Salinas); check maximum pairwise cosine
of the class-name embeddings before enabling them.

## Citation

```bibtex
@article{mahdavipour2026dgmhmamba,
  title   = {DGM-HMamba: Hierarchical dual-path Mamba with semantically anchored
             prototype evolution for cross-domain hyperspectral image
             classification under episodic meta-learning},
  author  = {Mahdavipour, Zarrin and Hu, Ling and Khader, Abdolraheem and Xiao, Liang},
  journal = {Neurocomputing (submitted)},
  year    = {2026}
}
```

## Data availability

All scenes are public benchmarks. Code, checkpoints, per-run logs, split
fingerprints, and the baseline re-runs are available in the releases listed
above.

## License

[MIT]
