# Spectral Evolution Search (SES): Implementation & Surrogate-Assisted Extensions

> **Status: Ongoing Research Project**  
> An unofficial PyTorch implementation of *Spectral Evolution Search : Efficient Inference-Time Scaling for Reward-Aligned Image Generation* (published  in ICML 2026) (SES) for inference-time alignment of diffusion models, extended with lightweight online surrogate modeling (**SES-GNN**) under strict evaluation budgets (`NRE = 200`).

---

## 1. Overview & Motivation

Inference-time scaling for text-to-image diffusion models optimizes the initial latent noise $x_0 \sim \mathcal{N}(0, I)$ to maximize a black-box reward (e.g., CLIP alignment) without modifying model weights. Standard evolutionary search in the full SD v1.5 latent space ($4 \times 64 \times 64 = 16{,}384$ dimensions) is sample-inefficient under tight compute budgets.

Following SES, this repository restricts search to the 3-level Haar DWT low-frequency approximation subband $LL_3 \in \mathbb{R}^{4 \times 8 \times 8}$ (**256 dimensions**), keeping all high-frequency detail bands fixed per seed. On top of this subspace, we investigate **Surrogate-Assisted Evolutionary Algorithms (SAEA)** to accelerate convergence and improve sample efficiency within 200 reward evaluations.

### Key Findings So Far
* **Lightweight Grid GNN Surrogate (`SES-GNN`) improves win rate and mid-budget efficiency:** Across 9 prompts × 10 seeds with 20-step DPM-Solver++ on SD v1.5, `SES-GNN` achieves an **76.67% win rate vs. Best-of-N** (compared to 70.0% for `SES(CEM)`), perfrom better `SES(CEM)` on **7/9 prompts**, and reduces variance across seeds.
* **Negative Result — Coarse-to-Fine Schedules (`SES-Progressive`):** Progressive level scheduling (`level 4 → 3`) underperforms fixed `level = 3` under `NRE = 200` (`33.69` vs. `34.38`), as overly restrictive early dimensions limit structural exploration within 20 generations.
* **Identified Failure Mode:** On complex multi-attribute spatial prompts, greedy top-$k$ surrogate pre-screening can cause premature local convergence compared to unscreened CEM. Addressing this via uncertainty-aware acquisition is the focus of our next iteration.

---

## 2. Method: `SES-GNN`

Because 2D Haar DWT preserves spatial locality, the 256-D search vector $u$ maps directly to an $8 \times 8$ spatial grid where each node represents a local low-frequency region:

* **Graph Representation:** $N = 64$ nodes connected by a fixed 4-neighbor grid adjacency matrix with self-loops ($\tilde{A} = D^{-1/2} A D^{-1/2}$). Each node carries a **6-D feature vector**: 4 latent channel coefficients plus normalized 2D spatial coordinates $(y, x) \in [-1, 1]^2$ to break spatial symmetry for positional prompts.
* **Architecture (`GridGNNSurrogate`, 4,577 parameters):** `Linear(6→32)` $\to$ 2 residual GCN layers (`hidden_dim=32`, `LayerNorm`, `SiLU`, `Dropout=0.15`) $\to$ `Mean + Max` global readout (`64-D`) $\to$ 2-layer MLP head outputting a scalar ranking logit.
* **Online Training & Pre-screening:** Trained online from the evaluation archive using **RankNet pairwise ranking loss** (`softplus(-(s_i - s_j))` for all pairs with $y_i > y_j + 10^{-4}$). After 20 warm-up evaluations, each CEM iteration samples 100 candidates and selects the top-8 predicted scores (exploitation) plus 2 random candidates (exploration) for true diffusion evaluation.

---

## 3. Experimental Results

### Setup
* **Model & Reward:** Stable Diffusion v1.5 (20-step DPM-Solver++, CFG = 7.5, $512 \times 512$) + `openai/clip-vit-large-patch14`
* **Budget & Space:** `NRE = 200`, `pop_size = 10`, `elite_size = 5`, fixed Haar DWT `level = 3` ($D = 256$, shared high-frequency base noise per seed)
* **Evaluation:** 9 diverse prompts (color binding, spatial relations, counting, composition) × 10 seeds ($n = 90$ runs per method)

### Overall Performance (`NRE = 200`, 20-step DPM)

| Method | Mean ± Std | Median | $\Delta$ vs. BoN | Win Rate vs. BoN |
| :--- | :---: | :---: | :---: | :---: |
| **BoN** (Random Search) | 33.25 ± 2.66 | 33.81 | — | — |
| **SES(CEM)** | 33.85 ± 2.63 | 34.34 | +0.60 | 68.9% |
| **SES-GNN (Ours)** | **34.06 ± 2.51** | **34.41** | **+0.81** | **76.7%** |

> *Note on per-prompt behavior:* `SES-GNN` performs better than `SES(CEM)` on 6/9 prompts.

### Scaling Curves

![Inference-Time Scaling Curve](assets/scaling_curve.png)

<details>
<summary>Per-prompt scaling curves (9 prompts × 10 seeds)</summary>

![Per-Prompt Scaling Curves](assets/scaling_curves_per_prompt.png)

</details>

### Qualitative Comparison

Visual comparison under the same initial seed (`seed = 51`, 20-step DPM, `NRE = 200`), illustrating improved prompt alignment without over-saturation or structural artifacts.

<p align="center">
  <img src="assets/qualitative_seed_43.png" width="95%" alt="Qualitative Comparison">
</p>

---

## 4. Repository Structure

```text
.
├── algorithms/
│   ├── __init__.py          # Algorithm registry
│   ├── bon.py               # Best-of-N baseline
│   ├── ses_cem.py           # Standard SES with Cross-Entropy Method
│   ├── ses_cma.py           # CMA-ES / Sep-CMA-ES 
│   └── saea_gnn.py          # GNNSurrogate + online RankNet pre-screening
│   └── ses_progressive.py   # Coarse-to-fine 
├── spaces.py                # 2D Haar DWT LowFreqSpace wrapper
├── models.py                # SD v1.5 + CLIP evaluation pipeline
├── main.py                  # Experiment runner
└── analyze.py               # Aggregation, win-rate statistics, and plotting