"""Unified experiment runner for SOP and MOP Spectral Evolution Search."""
import argparse
import json
import os
import re
import time
from typing import List, Tuple

import numpy as np
import torch

from algorithms import ALGORITHMS, build_optimizer
from engine import run_search
from models import MultiReward, SD15Generator
from samplers import SAMPLERS, get_sampler
from spaces import LowFreqSpace
from surrogates import SURROGATES, build_surrogate
from prompts import load_prompts

DEFAULT_PROMPTS = [
    "A black colored car.",
    "An orange colored sandwich.",
    "A red colored dog.",
    "A photo of a wine glass on a wooden table.",
    "A cat wearing a small hat, studio lighting.",
    "A blue backpack on the left of a yellow umbrella.",
    "Four apples arranged in a row on a marble counter.",
    "A ceramic teapot shaped like an elephant, warm morning light.",
    "An astronaut riding a horse on Mars, photorealistic.",
]

REWARD_CHOICES = ["clip", "aesthetic", "pickscore", "imagereward", "hpsv2"]


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s)[:60].strip("_")


def save_json(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2, ensure_ascii=False)


def parse_config_spec(spec: str) -> Tuple[str, str, str]:
    """Parse 'algo+surrogate+sampler' (e.g. 'cem+gnn_rank+lhs')."""
    parts = [p.strip().lower() for p in spec.split("+")]
    if len(parts) != 3:
        raise ValueError(
            f"Invalid config '{spec}'. Expected 'algo+surrogate+sampler', e.g. 'cem+gnn_rank+lhs'."
        )
    algo, surr, samp = parts
    if algo not in ALGORITHMS:
        raise ValueError(f"Unknown algo '{algo}' in '{spec}'. Choices: {list(ALGORITHMS)}")
    if surr not in SURROGATES:
        raise ValueError(f"Unknown surrogate '{surr}' in '{spec}'. Choices: {list(SURROGATES)}")
    if samp not in SAMPLERS:
        raise ValueError(f"Unknown sampler '{samp}' in '{spec}'. Choices: {list(SAMPLERS)}")
    return algo, surr, samp


def run_determinism_check(generator: SD15Generator, img_dir: str) -> float:
    print("\n--- [1] Determinism & Speed Check ---", flush=True)
    prompt = "A black colored car."
    x0 = np.random.default_rng(0).standard_normal(generator.LATENT_SHAPE)
    img_a = generator.generate(prompt, x0)
    img_b = generator.generate(prompt, x0)
    diff = np.abs(np.asarray(img_a, dtype=float) - np.asarray(img_b, dtype=float)).max()
    print(f"max pixel diff for same noise: {diff:.6f} (should be ~0)", flush=True)

    t0 = time.time()
    for i in range(5):
        generator.generate(
            prompt, np.random.default_rng(i).standard_normal(generator.LATENT_SHAPE)
        )
    sec_per_img = (time.time() - t0) / 5.0
    print(f"seconds per image: {sec_per_img:.3f}s", flush=True)
    img_a.save(os.path.join(img_dir, "determinism_check_sample.png"))
    return sec_per_img


def parse_args():
    parser = argparse.ArgumentParser(description="Unified SOP/MOP Spectral Evolution Search")
    parser.add_argument("--out_dir", type=str, default="./exp_results", help="Output directory")

    # Component selection (single config or batch of configs)
    parser.add_argument("--algo", type=str, default="cem", choices=list(ALGORITHMS.keys()))
    parser.add_argument("--surrogate", type=str, default="none", choices=list(SURROGATES.keys()))
    parser.add_argument("--sampler", type=str, default="random", choices=list(SAMPLERS.keys()))
    parser.add_argument(
        "--configs",
        type=str,
        nargs="+",
        default=None,
        help="Optional list of 'algo+surrogate+sampler' specs; overrides --algo/--surrogate/--sampler",
    )

    # Objective & evaluation rewards
    parser.add_argument(
        "--opt_rewards",
        type=str,
        nargs="+",
        default=["clip"],
        choices=REWARD_CHOICES,
        help="Rewards optimized by algorithm (1=SOP, >=2=MOP)",
    )
    parser.add_argument(
        "--eval_rewards",
        type=str,
        nargs="+",
        default=None,
        choices=REWARD_CHOICES,
        help="All rewards logged per NRE (defaults to --opt_rewards)",
    )

    # Search & subspace hyperparameters
    parser.add_argument("--nre", type=int, default=200, help="Total NRE budget per run")
    parser.add_argument("--init_size", type=int, default=None, help="Gen-0 samples (auto if None)")
    parser.add_argument("--batch_size", type=int, default=None, help="Per-gen evaluations (auto if None)")
    parser.add_argument("--pop_size", type=int, default=20, help="Population size for NSGA-II / CMA")
    parser.add_argument("--elite", type=int, default=5, help="Elite size K for CEM (SES default: 5)")
    parser.add_argument("--gamma", type=float, default=1e-5, help="Momentum gamma for CEM (SES default: 1e-5)")
    parser.add_argument("--oversample_ratio", type=int, default=10, help="Candidate pool multiplier for surrogate")
    parser.add_argument("--warmup", type=int, default=20, help="Min evals before enabling surrogate")
    parser.add_argument("--explore_ratio", type=float, default=0.2, help="Random exploration ratio in surrogate")
    parser.add_argument("--level", type=int, default=3, help="Wavelet decomposition level J")
    parser.add_argument("--wavelet", type=str, default="haar", help="Wavelet basis (haar / db1)")

    # Experiment control
    # Prompt selection (aligned with SES paper: DrawBench 200 prompts)
    parser.add_argument(
        "--prompt_set",
        type=str,
        default="drawbench",
        choices=["drawbench", "default", "file"],
        help="Prompt benchmark: drawbench (200 prompts, paper default), default (9), or file",
    )
    parser.add_argument("--prompt_file", type=str, default=None, help="Local prompt .csv/.txt path")
    parser.add_argument(
        "--num_prompts",
        type=int,
        default=None,
        help="Number of prompts to run (None = all prompts in the set)",
    )
    parser.add_argument(
        "--prompt_sample",
        type=str,
        default="stratified",
        choices=["stratified", "head", "random"],
        help="How to subsample when --num_prompts is set (default: stratified across categories)",
    )
    parser.add_argument("--prompt_seed", type=int, default=42, help="Seed for prompt subsampling")
    parser.add_argument(
        "--prompt_categories",
        type=str,
        nargs="+",
        default=None,
        help="Optional DrawBench category filter, e.g. Colors Counting Positional",
    )

    # Seed & runs (single base seed + number of runs)
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (run i uses seed + i)")
    parser.add_argument("--runs", type=int, default=5, help="Number of runs per prompt (paper default: 5)")

    # Execution control
    parser.add_argument("--use_lcm", action="store_true", help="Use 4-step LCM-LoRA proxy")
    parser.add_argument("--smoke", action="store_true", help="Quick test (1 prompt, 1 run, NRE=20)")
    parser.add_argument("--skip_check", action="store_true", help="Skip determinism check")
    parser.add_argument("--no_images", action="store_true", help="Skip saving final selected images")

    return parser.parse_args()


def resolve_batch_sizes(algo: str, sampler: str, budget: int, args) -> Tuple[int, int]:
    """Choose sensible default init_size / batch_size per algorithm."""
    if algo == "bon" and sampler == "lhs":
        # Stratified LHS over the entire budget
        init_sz = budget if args.init_size is None else args.init_size
        batch_sz = args.batch_size if args.batch_size is not None else 10
        return init_sz, batch_sz

    if algo == "nsga2":
        default_b = args.pop_size
    else:
        default_b = 10  # SES paper default N=10

    batch_sz = default_b if args.batch_size is None else args.batch_size
    init_sz = batch_sz if args.init_size is None else args.init_size
    return init_sz, batch_sz


def main():
    args = parse_args()

    opt_rewards = [r.lower() for r in args.opt_rewards]
    eval_rewards = [r.lower() for r in (args.eval_rewards or opt_rewards)]
    for r in opt_rewards:
        if r not in eval_rewards:
            eval_rewards.append(r)

    if args.configs:
        config_tuples = [parse_config_spec(c) for c in args.configs]
    else:
        config_tuples = [(args.algo.lower(), args.surrogate.lower(), args.sampler.lower())]

    prompts = load_prompts(
        prompt_set=args.prompt_set,
        prompt_file=args.prompt_file,
        num_prompts=1 if args.smoke else args.num_prompts,
        sample_mode=args.prompt_sample,
        prompt_seed=args.prompt_seed,
        categories=args.prompt_categories,
    )
    n_runs = 1 if args.smoke else args.runs
    seeds = [args.seed + i for i in range(n_runs)]
    nre = 20 if args.smoke else args.nre

    rec_dir = os.path.join(args.out_dir, "records")
    noise_dir = os.path.join(args.out_dir, "noises")
    img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(rec_dir, exist_ok=True)
    os.makedirs(noise_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    print(
        f"[GPU] cuda={torch.cuda.is_available()}, count={torch.cuda.device_count()}"
        + (f", device={torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""),
        flush=True,
    )

    generator = SD15Generator(use_lcm=args.use_lcm)
    reward_model = MultiReward(eval_rewards)

    if not args.skip_check:
        sec_per_img = run_determinism_check(generator, img_dir)
        total_imgs = len(prompts) * len(config_tuples) * len(seeds) * nre
        print(
            f"[Estimate] {total_imgs} images (~{total_imgs * sec_per_img / 60.0:.1f} min)",
            flush=True,
        )

    save_json(
        os.path.join(args.out_dir, "meta.json"),
        {
            "mode": "multi_objective" if len(opt_rewards) >= 2 else "single_objective",
            "configs": [f"{a}+{su}+{sa}" for a, su, sa in config_tuples],
            "opt_rewards": opt_rewards,
            "eval_rewards": eval_rewards,
            "prompt_set": args.prompt_set,
            "num_prompts": len(prompts),
            "prompt_sample": args.prompt_sample,
            "nre": nre,
            "base_seed": args.seed,
            "runs": n_runs,
            "seeds": seeds,
            "level": args.level,
            "wavelet": args.wavelet,
            "use_lcm": args.use_lcm,
            "prompts": prompts,
        },
    )

    print(
        f"\n--- [Run] opt={opt_rewards} | eval={eval_rewards} | "
        f"configs={len(config_tuples)} | prompts={len(prompts)} | seeds={seeds} | NRE={nre} ---",
        flush=True,
    )

    for p in prompts:
        def make_eval_fn(prompt_str: str):
            def eval_fn(x0: np.ndarray):
                img = generator.generate(prompt_str, x0)
                return reward_model.score_dict(prompt_str, img)
            return eval_fn

        eval_fn = make_eval_fn(p)
        p_safe = safe_name(p)

        for algo_name, surr_name, samp_name in config_tuples:
            run_tag = f"{algo_name}+{surr_name}+{samp_name}"
            init_sz, batch_sz = resolve_batch_sizes(algo_name, samp_name, nre, args)

            for s in seeds:
                stem = f"{safe_name(run_tag)}__{p_safe}__s{s}"
                rec_path = os.path.join(rec_dir, f"{stem}.json")
                noise_path = os.path.join(noise_dir, f"{stem}.npy")

                if os.path.exists(rec_path) and os.path.exists(noise_path):
                    print(f"  [Skip cached] {run_tag:22s} | s={s} | {p[:40]}", flush=True)
                    continue

                t0 = time.time()
                space_rng = np.random.default_rng(s)
                space = LowFreqSpace(generator.LATENT_SHAPE, args.level, args.wavelet, space_rng)

                decay_gens = max(1, (nre - init_sz) // max(1, batch_sz))
                optimizer = build_optimizer(
                    algo_name,
                    dim=space.dim,
                    n_obj=len(opt_rewards),
                    seed=s,
                    pop_size=args.pop_size if algo_name == "nsga2" else batch_sz,
                    elite=args.elite,
                    gamma=args.gamma,
                    decay_gens=decay_gens,
                )
                surrogate = build_surrogate(
                    surr_name,
                    latent_shape=generator.LATENT_SHAPE,
                    level=args.level,
                    explore_ratio=args.explore_ratio,
                    seed=s,
                )
                sampler = get_sampler(samp_name)

                res = run_search(
                    space=space,
                    optimizer=optimizer,
                    eval_fn=eval_fn,
                    opt_rewards=opt_rewards,
                    eval_rewards=eval_rewards,
                    budget=nre,
                    init_size=init_sz,
                    batch_size=batch_sz,
                    sampler=sampler,
                    surrogate=surrogate,
                    oversample_ratio=args.oversample_ratio,
                    warmup=args.warmup,
                    seed=s,
                )

                save_json(rec_path, res.to_json_dict(run_tag=run_tag, prompt=p, seed=s))
                np.save(noise_path, np.asarray(res.selected_x0s, dtype=np.float32))

                if not args.no_images:
                    for k_idx, x0 in enumerate(res.selected_x0s):
                        img = generator.generate(p, x0)
                        img.save(os.path.join(img_dir, f"{stem}_k{k_idx:02d}.png"))

                if res.is_multi_objective:
                    summary = f"PF={len(res.selected_indices):2d}"
                else:
                    summary = f"best={res.selected_scores[0, 0]:.3f}"
                print(
                    f"  done: {run_tag:22s} | s={s} | {summary:12s} | "
                    f"{time.time()-t0:5.1f}s | {p[:38]}",
                    flush=True,
                )

    print(f"\n[Done] Records saved under {args.out_dir}/records", flush=True)


if __name__ == "__main__":
    main()