"""Prompt dataset loaders aligned with SES (DrawBench 200 prompts / 11 categories)."""
import csv
import os
import urllib.request
from collections import defaultdict
from typing import List, Optional, Tuple

import numpy as np

DRAWBENCH_CSV_URL = (
    "https://huggingface.co/datasets/sayakpaul/drawbench/resolve/main/"
    "DrawBench%20Prompts%20-%20Sheet1.csv"
)

DEFAULT_9_PROMPTS = [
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


def _default_cache_path() -> str:
    cache_root = os.environ.get("HF_HOME", os.path.expanduser("~/.cache"))
    cache_dir = os.path.join(cache_root, "ses_prompts")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, "drawbench.csv")


def load_drawbench_entries(csv_path: Optional[str] = None) -> List[Tuple[str, str]]:
    """Return list of (prompt, category) from DrawBench CSV (auto-downloads if missing)."""
    path = csv_path or _default_cache_path()
    if not os.path.exists(path):
        print(f"[Prompts] Downloading DrawBench CSV to {path} ...", flush=True)
        urllib.request.urlretrieve(DRAWBENCH_CSV_URL, path)

    entries: List[Tuple[str, str]] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if not row or not row[0].strip():
                continue
            prompt_text = row[0].strip()
            category = row[1].strip() if len(row) > 1 else "Unknown"
            # Skip header row (e.g. "Prompts,Category")
            if i == 0 and prompt_text.lower() in {"prompt", "prompts"}:
                continue
            entries.append((prompt_text, category))
    return entries


def _stratified_select(
    entries: List[Tuple[str, str]], num_prompts: int, seed: int
) -> List[Tuple[str, str]]:
    """Round-robin stratified selection across categories so all 11 DrawBench types appear."""
    rng = np.random.default_rng(seed)
    by_cat = defaultdict(list)
    for item in entries:
        by_cat[item[1]].append(item)

    cat_names = list(by_cat.keys())
    for c in cat_names:
        idx = rng.permutation(len(by_cat[c]))
        by_cat[c] = [by_cat[c][j] for j in idx]

    selected: List[Tuple[str, str]] = []
    cursors = {c: 0 for c in cat_names}
    while len(selected) < num_prompts:
        progressed = False
        for c in cat_names:
            if cursors[c] < len(by_cat[c]):
                selected.append(by_cat[c][cursors[c]])
                cursors[c] += 1
                progressed = True
                if len(selected) >= num_prompts:
                    break
        if not progressed:
            break
    return selected


def load_prompts(
    prompt_set: str = "drawbench",
    prompt_file: Optional[str] = None,
    num_prompts: Optional[int] = None,
    sample_mode: str = "stratified",
    prompt_seed: int = 42,
    categories: Optional[List[str]] = None,
) -> List[str]:
    """
    Load prompts according to CLI config.

    Args:
        prompt_set: 'drawbench' (paper default, 200 prompts), 'default' (original 9), or 'file'.
        prompt_file: Local .txt (one prompt per line) or .csv path when prompt_set='file'.
        num_prompts: Optional cap on number of prompts to run. None = all prompts.
        sample_mode: 'stratified' (balanced across categories), 'head' (in order), or 'random'.
        prompt_seed: RNG seed used for 'stratified' or 'random' subsampling.
        categories: Optional whitelist of DrawBench categories (case-insensitive).
    """
    key = prompt_set.lower()
    if key == "default":
        entries = [(p, "default") for p in DEFAULT_9_PROMPTS]
    elif key == "drawbench":
        entries = load_drawbench_entries(prompt_file)
    elif key == "file":
        if not prompt_file or not os.path.exists(prompt_file):
            raise FileNotFoundError(f"prompt_file not found: {prompt_file}")
        if prompt_file.lower().endswith(".csv"):
            entries = load_drawbench_entries(prompt_file)
        else:
            with open(prompt_file, "r", encoding="utf-8") as f:
                entries = [(line.strip(), "custom") for line in f if line.strip()]
    else:
        raise ValueError(f"Unknown prompt_set '{prompt_set}'. Choose from: drawbench, default, file")

    if categories:
        allowed = {c.lower() for c in categories}
        entries = [e for e in entries if e[1].lower() in allowed]
        if not entries:
            raise ValueError(f"No prompts matched categories={categories}")

    if num_prompts is not None and num_prompts < len(entries):
        if sample_mode == "head":
            entries = entries[:num_prompts]
        elif sample_mode == "random":
            rng = np.random.default_rng(prompt_seed)
            idx = rng.choice(len(entries), size=num_prompts, replace=False)
            entries = [entries[int(i)] for i in sorted(idx)]
        elif sample_mode == "stratified":
            entries = _stratified_select(entries, num_prompts, seed=prompt_seed)
        else:
            raise ValueError(f"Unknown sample_mode '{sample_mode}'")

    return [p for p, _ in entries]