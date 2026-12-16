# Multi-Objective Spectral Evolution Search (MO-SES)

> **Status: Active Research Project (v2 — Multi-Objective & 5-Reward Framework)**  
> A re-implementation of *Spectral Evolution Search (SES)*, extended to Multi-Objective, gradient-free, inference-time alignment of text-to-image diffusion models under tight evaluation budgets (`NRE = 200`).
>
> **Research Evolution:** For our earlier **Phase 1 Single-Objective Study** ( runs on `SES-GNN`, `SES-CMA`, and `SES-Progressive` negative results), see [`docs/phase1.md`](docs/phase1.md).

---

## 1. Motivation & Core Idea

Optimizing initial latent noise $x_0 \sim \mathcal{N}(0, I)$ at inference time aligns diffusion outputs without fine-tuning model weights. However, our earlier single-objective study and follow-up diagnostics revealed two core bottlenecks under tight budgets (`NRE = 200`):

* **Single-Objective Reward Hacking:** Optimizing one scalar reward (e.g., CLIP or Aesthetic alone) causes severe cross-metric degradation—dropping prompt subjects, distorting anatomy, or collapsing visual quality.

This codebase extends low-frequency Haar DWT search ($LL_3 \in \mathbb{R}^{4 \times 8 \times 8}$, 256-D) into a **Surrogate-Assisted Multi-Objective Evolutionary Algorithm (SA-MOEA)** paired with a **unified 5-reward, zero-leakage evaluation pipeline**.

---

## 2. Key Technical Contributions

* **Norm-Preserving Latin Hypercube Sampling (LHS) in DWT Subspace:** Replaces pure Gaussian random initialization with stratified LHS in the low-frequency approximation band to improve early hypersphere coverage.
* **Multi-Objective Pareto Optimization (`NSGA-II`) + Knee Selection:** Jointly optimizes complementary human-preference objectives (`ImageReward + HPSv2`) via variation operators, recovering a full Pareto front (`Max-IR`, `Knee`, `Max-HPS`) within a single `200-NRE` run.
* **Online Pairwise-Ranking Surrogates (`GNN` & `CNN` Rankers):** Trains lightweight spatial ranking surrogates online from evaluated noise-score pairs to pre-screen $10\times$ oversampled offspring before diffusion denoising.
* **Unified 5-Reward & Zero-Leakage Statistical Pipeline (`models.py`, `analyze.py`):**
  * Evaluates every generated sample across **CLIP**, **LAION Aesthetic v2**, **PickScore v1**, **ImageReward v1.0**, and **HPSv2 (v2.1)** (with runtime compatibility shims supporting legacy BLIP modules under `transformers >= 5.0`).
  * Automates exact $O(N \log N)$ 2D Hypervolume calculation, paired Wilcoxon signed-rank tests, win rates, zero-leakage cross-reward tables, and per-prompt visual galleries.

---

## 3. Experimental Highlights (`NRE = 200`, SD v1.5)

Pilot benchmark on a stratified 5-prompt DrawBench subset × 5 paired seeds (`25 runs` per configuration, 20-step DPM-Solver++, `CFG = 7.5`).

### A. Multi-Objective Alignment (`ImageReward + HPSv2`) — Zero-Leakage 5-Reward Evaluation
To prevent selection leakage, MOP solutions (`Knee`, `Max-IR`, `Max-HPS`) are selected **strictly** on the optimization targets (`ImageReward`, `HPSv2`) and evaluated on all  metrics (`ImageReward`, `HPSv2`, `CLIP`, `Aesthetic`, `PickScore`):

| Method | Selection | ImageReward ↑ | HPSv2 ↑ | CLIP (unseen) ↑ | Aesthetic (unseen) ↑ | PickScore (unseen) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `CEM + Random` (SOP-IR) | Best | **1.847** | 30.03 | 28.96 | 5.53 | 22.70 |
| `CEM + Random` (SOP-HPS) | Best | 1.578 | **32.44** | 28.79 | **5.64** | **22.97** |
| `BoN + Random` | - | 1.699 | 31.23 | 28.69 | 5.52 | 22.79 |
| **`NSGA-II + LHS`** | **Knee** | **1.727** | 32.12 | 28.90 | 5.57 | **22.92** |
| **`NSGA-II + GNN-Rank + LHS`** | **Knee** | 1.716 | **32.24** | **29.27** | 5.49 | 22.86 |
| `NSGA-II + GNN-Rank + LHS` | Max-IR | 1.832 | 30.56 | 29.39 | 5.53 | 22.58 |
| `NSGA-II + GNN-Rank + LHS` | Max-HPS | 1.616 | 32.40 | 29.18 | 5.52 | 22.83 |

### Key Takeaways

* **Single-run trade-off:** A single `200-NRE` NSGA-II run nearly matches the endpoints of two separate single-objective CEM runs, while its Knee Point avoids the sharp secondary-metric drop seen in single-objective search.
* **Outperforms Best-of-N:** Both NSGA-II variants clearly beat `BoN` on the optimization targets (`+0.88` to `+1.00` on Knee `HPSv2`) while staying broadly competitive across the three held-out metrics (`CLIP`, `Aesthetic`, `PickScore`).
* **Current limitations:** Targeting `ImageReward + HPSv2` noticeably reduces the visual artifacts we observed under `CLIP + Aesthetic`, though minor limb and object-scale issues from SD v1.5 remain. Adding `GNN-Rank` boosts `HPSv2` and held-out `CLIP`, but greedy pre-screening can occasionally cause premature convergence, leaving plain `NSGA-II + LHS` slightly ahead on held-out `Aesthetic` and `PickScore`.


### Visual Overview

![SOP vs MOP Trade-off Overview](assets/phase2/ir_hps_analysis_overview.png)

<p align="center">
  <img src="assets/phase2/gallery_A_red_car_and_a_white_sheep.png" width="98%" alt="Qualitative Comparison: A red car and a white sheep">
</p>

---

## 4. Repository Structure

```text
.
├── main.py                           # Unified CLI for SOP / MOP experiments across benchmarks
├── engine.py                         # Optimization loop (LHS/random init, surrogate pre-screening, logging)
├── models.py                         # SD v1.5 / LCM-LoRA generator & 5-reward evaluator
├── spaces.py                         # 2D Haar DWT low-frequency subspace parameterization
├── algorithms/                       # Black-box optimizers (BoN, CEM, NSGA-II, etc.)
├── surrogates/                       # Online pairwise-ranking surrogates (GNN / CNN rankers)
├── analyze.py                        # Exact 2D HV, paired Wilcoxon tests, CSV exports, and galleries
├── docs/
│   └── phase1_single_objective.md    # Archived Phase 1 SOP study (9 prompts × 10 seeds, ablations)
└── assets/
    ├── phase2/                       # Multi-objective trade-off plots & visual galleries
    └── phase1/                       # Phase 1 scaling curves & qualitative comparisons

