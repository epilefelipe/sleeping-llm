"""
Experiment 27: Validation of `compute_casali_pci` sensitivity and threshold variants (Issue #5).

Measures how `compute_casali_pci` responds to paired focal impulses of known, increasing
amplitude (including exact 0.0) on intact and residual-damped language models, and compares
five threshold rules:

  1. `global_p99`            : repository default single scalar 99th percentile on 1 jitter pass
  2. `per_layer_p99`         : per-layer 99th percentile across K jitter realizations (all tokens)
  3. `bootstrap_max_all`     : Casali et al. (2013) per-layer bootstrap max-statistic (all tokens)
  4. `bootstrap_max_no_pos0` : same bootstrap max-statistic excluding unpulsed token position 0
  5. `per_cell_p99`          : per-(layer, token) 99th percentile across K jitter realizations

Includes four complementary components in one reproducible run:
  - Part A1: 2D [layers, tokens] L2-norm amplitude x damping sweep on GPT-2, Pythia-160M, and
             Qwen2.5-0.5B (3 prompts x 4 alphas x 3 seeds x 13 amplitudes, intact & state thresholds).
  - Part A2: 3D [layers, tokens, d_model] full hidden-state faithful Casali sweep on the same
             three models (domain_a_consciousness, seed 42, intact vs damped alpha=0.05).
  - Part B : Re-analysis of all 90 archived Qwen3-4B paired-response `.npz` records from PR #1,
             isolating depth norm heterogeneity and the pos=0 attention-sink outlier.
  - Part C : Exact synthetic finite-size geometry control comparing a growing causal wedge,
             causal-cone random bits, and full-grid random bits across occupancy p1.

All scores are reported strictly as descriptive complexity statistics of paired perturbation
responses (`docs/METRIC_REFRAME.md`); no consciousness or integration claim is made.

Usage:
  python experiments/27_pci_sensitivity_and_thresholds.py [--models gpt2 EleutherAI/pythia-160m Qwen/Qwen2.5-0.5B]
"""

import argparse
import glob
import importlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy
from scipy.stats import spearmanr
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.coma.adapter import resolve_architecture  # noqa: E402
from src.coma.hooks import induce_coma  # noqa: E402
from src.comabench.models import free_memory, load_model  # noqa: E402
from src.comabench.records import REPO_ROOT, new_run, save_run  # noqa: E402
from src.metrics.evoked import (  # noqa: E402
    Impulse,
    capture_block_outputs,
    jitter_noise_realizations,
    paired_evoked_responses,
    paired_evoked_tensors,
)
from src.metrics.pci import (  # noqa: E402
    compute_bootstrap_max_thresholds,
    compute_casali_pci_with_thresholds,
    compute_per_cell_thresholds,
    compute_per_layer_thresholds,
    pci_from_binary_matrix,
)

exp04 = importlib.import_module("experiments.04_rigorous_comabench_suite")

DEFAULT_MODELS = ["gpt2", "EleutherAI/pythia-160m", "Qwen/Qwen2.5-0.5B"]
PULSE_LAYER = 3
ALPHAS = [1.0, 0.70, 0.30, 0.05]
SEEDS = [42, 123, 999]
AMPLITUDE_FACTORS = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.5, 5.0, 10.0]
FULL_STATE_ALPHAS = [1.0, 0.05]
FULL_STATE_AMPLITUDES = [0.0, 0.05, 0.25, 1.0, 2.5, 10.0]
VARIANT_ORDER = [
    "global_p99",
    "per_layer_p99",
    "bootstrap_max_all",
    "bootstrap_max_no_pos0",
    "per_cell_p99",
]
FULL_STATE_VARIANTS = ["global_p99", "bootstrap_max_all", "bootstrap_max_no_pos0"]


def _safe_spearman(xs: List[float], ys: List[float]) -> Optional[float]:
    arr_x = np.asarray(xs, dtype=np.float64)
    arr_y = np.asarray(ys, dtype=np.float64)
    if arr_x.size < 3 or np.allclose(arr_x, arr_x[0]) or np.allclose(arr_y, arr_y[0]):
        return None
    val = float(spearmanr(arr_x, arr_y).statistic)
    return None if not np.isfinite(val) else val


def _floor_scalar(val: float) -> float:
    return 1e-4 if val <= 1e-9 else float(val)


def intact_block3_norm(model, inputs) -> float:
    with capture_block_outputs(model) as store, torch.no_grad():
        model(**inputs)
    return float(np.linalg.norm(store[PULSE_LAYER], axis=-1).mean())


def build_threshold_suite(
    realizations: np.ndarray,
    percentile: float = 99.0,
    n_boot: int = 500,
    boot_seed: int = 0,
    variants: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Computes the threshold suite from K baseline realizations `(K, L, T)` or `(K, L, T, D)`."""
    selected = set(variants or VARIANT_ORDER)
    suite: Dict[str, Any] = {}
    if "global_p99" in selected:
        suite["global_p99"] = _floor_scalar(float(np.percentile(np.abs(realizations[0]), percentile)))
    if "per_layer_p99" in selected:
        suite["per_layer_p99"] = compute_per_layer_thresholds(
            realizations, significance_percentile=percentile, exclude_pos0=False
        )
    if "bootstrap_max_all" in selected:
        suite["bootstrap_max_all"] = compute_bootstrap_max_thresholds(
            realizations, significance_percentile=percentile, n_boot=n_boot,
            seed=boot_seed, exclude_pos0=False,
        )
    if "bootstrap_max_no_pos0" in selected:
        suite["bootstrap_max_no_pos0"] = compute_bootstrap_max_thresholds(
            realizations, significance_percentile=percentile, n_boot=n_boot,
            seed=boot_seed, exclude_pos0=True,
        )
    if "per_cell_p99" in selected:
        suite["per_cell_p99"] = compute_per_cell_thresholds(
            realizations, significance_percentile=percentile
        )
    return suite


def baseline_noise_diagnostics(realizations: np.ndarray) -> Dict[str, float]:
    """Summarizes depth heterogeneity and pos=0 attention-sink ratio on `(K, L, T)` noise."""
    abs_r = np.abs(realizations)
    layer_p99 = np.percentile(abs_r, 99.0, axis=(0, 2))
    layer_med = np.median(abs_r, axis=(0, 2))
    pos0_max = float(abs_r[:, :, 0].max())
    pos1_max = float(abs_r[:, :, 1:].max())
    pos0_p99 = float(np.percentile(abs_r[:, :, 0], 99.0))
    pos1_p99 = float(np.percentile(abs_r[:, :, 1:], 99.0))
    return {
        "global_p99_real0": float(np.percentile(abs_r[0], 99.0)),
        "layer_p99_min": float(layer_p99.min()),
        "layer_p99_median": float(np.median(layer_p99)),
        "layer_p99_max": float(layer_p99.max()),
        "depth_p99_ratio": float(layer_p99.max() / max(float(layer_p99.min()), 1e-12)),
        "depth_median_ratio": float(layer_med.max() / max(float(layer_med.min()), 1e-12)),
        "pos0_max": pos0_max,
        "pos1plus_max": pos1_max,
        "pos0_max_ratio": float(pos0_max / max(pos1_max, 1e-12)),
        "pos0_p99_ratio": float(pos0_p99 / max(pos1_p99, 1e-12)),
    }


def summarize_amplitude_curve(curve_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extracts objective sensitivity and shape diagnostics for a mean PCI-vs-amplitude curve."""
    zero_row = curve_rows[0]
    pos_rows = [r for r in curve_rows if r["amplitude_factor"] > 0.0]
    amps = [float(r["amplitude_factor"]) for r in pos_rows]
    pcis = [float(r["pci_mean"]) for r in pos_rows]
    pcis_raw = [float(r["pci_raw_mean"]) for r in pos_rows]
    rates = [float(r["activation_rate_mean"]) for r in pos_rows]
    nz_fracs = [float(r["nonzero_fraction"]) for r in pos_rows]

    peak_idx = int(np.argmax(pcis))
    peak_pci = pcis[peak_idx]
    peak_amp = amps[peak_idx]
    peak_raw = float(max(pcis_raw))
    end_pci = pcis[-1]
    post_peak_drop = float(peak_pci - end_pci)

    steps = [pcis[0] - float(zero_row["pci_mean"])] + [
        pcis[i] - pcis[i - 1] for i in range(1, len(pcis))
    ]
    max_pos_step = float(max(steps))

    onset_amp = next((a for a, nz in zip(amps, nz_fracs) if nz >= 0.5), None)
    first_nz_amp = next((a for a, p in zip(amps, pcis) if p > 0.0), None)
    n_nz_amps = int(sum(1 for p in pcis if p > 0.0))

    rho_pci = _safe_spearman(amps, pcis)
    rho_raw = _safe_spearman(amps, pcis_raw)
    rho_p1 = _safe_spearman(amps, rates)

    active_after_onset = [p for a, p in zip(amps, pcis) if onset_amp is not None and a >= onset_amp]
    if peak_pci == 0.0:
        pattern = "all_zero"
    elif post_peak_drop >= 0.05:
        pattern = "inverted_u"
    elif max_pos_step >= 0.25 and active_after_onset and (peak_pci - min(active_after_onset)) <= 0.10:
        pattern = "cliff"
    elif rho_pci is not None and rho_pci >= 0.85 and post_peak_drop < 0.05 and max_pos_step < 0.25:
        pattern = "graded_monotone"
    else:
        pattern = "non_monotone_or_flat"

    return {
        "zero_pci_mean": float(zero_row["pci_mean"]),
        "zero_activation_rate": float(zero_row["activation_rate_mean"]),
        "first_nonzero_amplitude": first_nz_amp,
        "onset_amplitude_50pct": onset_amp,
        "n_nonzero_amplitudes": n_nz_amps,
        "peak_amplitude": peak_amp if peak_pci > 0.0 else None,
        "peak_pci": peak_pci,
        "peak_pci_raw": peak_raw,
        "max_amp_pci": end_pci,
        "max_amp_pci_raw": float(pcis_raw[-1]),
        "max_amp_activation_rate": float(rates[-1]),
        "post_peak_drop": post_peak_drop,
        "max_positive_step": max_pos_step,
        "spearman_amp_pci": rho_pci,
        "spearman_amp_pci_raw": rho_raw,
        "spearman_amp_activation_rate": rho_p1,
        "pattern": pattern,
    }


def _evaluate_thresholds_on_evoked(
    evoked: np.ndarray,
    thresholds: Dict[str, Any],
    variants: List[str],
) -> Dict[str, Tuple[float, float, float]]:
    out = {}
    for v in variants:
        th = thresholds[v]
        pci_raw, rate = compute_casali_pci_with_thresholds(evoked, th, clip=False)
        pci_clip = float(np.clip(pci_raw, 0.0, 1.0))
        out[v] = (pci_clip, pci_raw, rate)
    return out


def run_model_2d_sweep(
    model,
    tokenizer,
    spec,
    lesion_layers: List[int],
    n_jitter: int,
    n_boot: int,
    noise_seed: int,
    boot_seed: int,
    percentile: float,
) -> Dict[str, Any]:
    device = next(model.parameters()).device

    # Pre-capture intact baselines & block-3 norms per prompt once.
    prompt_state = {}
    noise_diags: Dict[str, List[Dict[str, float]]] = {str(a): [] for a in ALPHAS}
    for item in exp04.PROMPT_BATTERY:
        inputs = tokenizer(item["prompt"], return_tensors="pt").to(device)
        seq_len = int(inputs["input_ids"].shape[1])
        t_stim = max(3, seq_len // 3)
        base_norm = intact_block3_norm(model, inputs)
        intact_reals = jitter_noise_realizations(
            model, inputs, n_realizations=n_jitter, seed=noise_seed, rng_seed=0
        )
        intact_th = build_threshold_suite(
            intact_reals, percentile=percentile, n_boot=n_boot, boot_seed=boot_seed
        )
        prompt_state[item["id"]] = {
            "inputs": inputs,
            "seq_len": seq_len,
            "t_stim": t_stim,
            "block3_norm": base_norm,
            "intact_reals": intact_reals,
            "intact_th": intact_th,
        }

    # Accumulators: [alpha_str][baseline_kind][variant][amp_idx] -> list of (pci, pci_raw, rate)
    acc: Dict[str, Dict[str, Dict[str, List[List[Tuple[float, float, float]]]]]] = {}
    evoked_stats: Dict[str, List[Dict[str, List[float]]]] = {}

    for alpha in ALPHAS:
        a_key = f"{alpha:.2f}"
        acc[a_key] = {
            bk: {v: [[] for _ in AMPLITUDE_FACTORS] for v in VARIANT_ORDER}
            for bk in ("intact_th", "state_th")
        }
        evoked_stats[a_key] = [{"max_vals": [], "mean_vals": []} for _ in AMPLITUDE_FACTORS]

        with induce_coma(model, lesion_layers, kind="residual", alpha=alpha):
            for item in exp04.PROMPT_BATTERY:
                ps = prompt_state[item["id"]]
                inputs = ps["inputs"]
                t_stim = ps["t_stim"]
                base_norm = ps["block3_norm"]
                intact_th = ps["intact_th"]

                if alpha == 1.0:
                    state_reals = ps["intact_reals"]
                    state_th = intact_th
                else:
                    state_reals = jitter_noise_realizations(
                        model, inputs, n_realizations=n_jitter, seed=noise_seed, rng_seed=0
                    )
                    state_th = build_threshold_suite(
                        state_reals, percentile=percentile, n_boot=n_boot, boot_seed=boot_seed
                    )
                noise_diags[str(alpha)].append(baseline_noise_diagnostics(state_reals))

                for seed in SEEDS:
                    impulses = [
                        Impulse(PULSE_LAYER, t_stim, factor * base_norm, seed=seed)
                        for factor in AMPLITUDE_FACTORS
                    ]
                    responses = paired_evoked_responses(model, inputs, impulses, rng_seed=seed)
                    for idx, evoked in enumerate(responses):
                        evoked_stats[a_key][idx]["max_vals"].append(float(np.abs(evoked).max()))
                        evoked_stats[a_key][idx]["mean_vals"].append(float(np.abs(evoked).mean()))
                        res_intact = _evaluate_thresholds_on_evoked(evoked, intact_th, VARIANT_ORDER)
                        res_state = (
                            res_intact
                            if alpha == 1.0
                            else _evaluate_thresholds_on_evoked(evoked, state_th, VARIANT_ORDER)
                        )
                        for v in VARIANT_ORDER:
                            acc[a_key]["intact_th"][v][idx].append(res_intact[v])
                            acc[a_key]["state_th"][v][idx].append(res_state[v])

    # Aggregate into clean curves + diagnostics
    curves: Dict[str, Any] = {}
    curve_summary: Dict[str, Any] = {}
    evoked_summary: Dict[str, Any] = {}
    for alpha in ALPHAS:
        a_key = f"{alpha:.2f}"
        curves[a_key] = {}
        curve_summary[a_key] = {}
        evoked_summary[a_key] = [
            {
                "amplitude_factor": factor,
                "max_abs_evoked_max": float(max(evoked_stats[a_key][i]["max_vals"])),
                "max_abs_evoked_mean": float(np.mean(evoked_stats[a_key][i]["max_vals"])),
                "mean_abs_evoked_mean": float(np.mean(evoked_stats[a_key][i]["mean_vals"])),
            }
            for i, factor in enumerate(AMPLITUDE_FACTORS)
        ]
        for bk in ("intact_th", "state_th"):
            curves[a_key][bk] = {}
            curve_summary[a_key][bk] = {}
            for v in VARIANT_ORDER:
                rows = []
                for idx, factor in enumerate(AMPLITUDE_FACTORS):
                    triples = acc[a_key][bk][v][idx]
                    p_clip = [t[0] for t in triples]
                    p_raw = [t[1] for t in triples]
                    rates = [t[2] for t in triples]
                    rows.append({
                        "amplitude_factor": factor,
                        "n": len(triples),
                        "pci_mean": float(np.mean(p_clip)),
                        "pci_std": float(np.std(p_clip)),
                        "pci_raw_mean": float(np.mean(p_raw)),
                        "pci_raw_max": float(np.max(p_raw)),
                        "activation_rate_mean": float(np.mean(rates)),
                        "activation_rate_std": float(np.std(rates)),
                        "nonzero_fraction": float(np.mean([x > 0.0 for x in p_clip])),
                    })
                curves[a_key][bk][v] = rows
                curve_summary[a_key][bk][v] = summarize_amplitude_curve(rows)

    # Damping slope at canonical 2.5x amplitude (and at 0.25x, 1.0x, 10.0x) across alphas
    alpha_slopes: Dict[str, Any] = {}
    for bk in ("intact_th", "state_th"):
        alpha_slopes[bk] = {}
        for v in VARIANT_ORDER:
            by_amp = {}
            for target_amp in (0.25, 1.0, 2.5, 10.0):
                amp_idx = AMPLITUDE_FACTORS.index(target_amp)
                vals = [curves[f"{a:.2f}"][bk][v][amp_idx]["pci_mean"] for a in ALPHAS]
                rates = [curves[f"{a:.2f}"][bk][v][amp_idx]["activation_rate_mean"] for a in ALPHAS]
                by_amp[str(target_amp)] = {
                    "pci_by_alpha": {f"{a:.2f}": val for a, val in zip(ALPHAS, vals)},
                    "activation_rate_by_alpha": {f"{a:.2f}": r for a, r in zip(ALPHAS, rates)},
                    "gap_1_minus_0.05": float(vals[0] - vals[-1]),
                    "spearman_alpha_pci": _safe_spearman(ALPHAS, vals),
                    "spearman_alpha_p1": _safe_spearman(ALPHAS, rates),
                }
            alpha_slopes[bk][v] = by_amp

    # Average baseline diagnostics across prompts per alpha
    avg_noise_diags = {}
    for alpha in ALPHAS:
        ds = noise_diags[str(alpha)]
        avg_noise_diags[f"{alpha:.2f}"] = {
            k: float(np.mean([d[k] for d in ds])) for k in ds[0]
        }

    prompt_meta = {
        pid: {
            "seq_len": ps["seq_len"],
            "t_stim": ps["t_stim"],
            "intact_block3_norm": ps["block3_norm"],
        }
        for pid, ps in prompt_state.items()
    }
    return {
        "prompt_meta": prompt_meta,
        "baseline_noise_diagnostics": avg_noise_diags,
        "evoked_magnitude_summary": evoked_summary,
        "curves": curves,
        "curve_summary": curve_summary,
        "damping_slopes": alpha_slopes,
    }


def run_model_3d_full_state_check(
    model,
    tokenizer,
    lesion_layers: List[int],
    n_jitter_full: int,
    n_boot: int,
    noise_seed: int,
    boot_seed: int,
    percentile: float,
) -> Dict[str, Any]:
    """Full [layers, tokens, d_model] faithful Casali check on prompt 0, seed 42."""
    device = next(model.parameters()).device
    item = exp04.PROMPT_BATTERY[0]
    inputs = tokenizer(item["prompt"], return_tensors="pt").to(device)
    seq_len = int(inputs["input_ids"].shape[1])
    t_stim = max(3, seq_len // 3)
    base_norm = intact_block3_norm(model, inputs)

    intact_full = jitter_noise_realizations(
        model, inputs, n_realizations=n_jitter_full, seed=noise_seed,
        rng_seed=0, return_full=True,
    )
    intact_th = build_threshold_suite(
        intact_full, percentile=percentile, n_boot=n_boot, boot_seed=boot_seed,
        variants=FULL_STATE_VARIANTS,
    )
    del intact_full

    out: Dict[str, Any] = {
        "prompt_id": item["id"],
        "seed": SEEDS[0],
        "seq_len": seq_len,
        "t_stim": t_stim,
        "n_jitter": n_jitter_full,
        "amplitudes": FULL_STATE_AMPLITUDES,
        "by_alpha": {},
    }
    for alpha in FULL_STATE_ALPHAS:
        a_key = f"{alpha:.2f}"
        with induce_coma(model, lesion_layers, kind="residual", alpha=alpha):
            if alpha == 1.0:
                th_state = intact_th
            else:
                state_full = jitter_noise_realizations(
                    model, inputs, n_realizations=n_jitter_full, seed=noise_seed,
                    rng_seed=0, return_full=True,
                )
                th_state = build_threshold_suite(
                    state_full, percentile=percentile, n_boot=n_boot, boot_seed=boot_seed,
                    variants=FULL_STATE_VARIANTS,
                )
                del state_full

            impulses = [
                Impulse(PULSE_LAYER, t_stim, f * base_norm, seed=SEEDS[0])
                for f in FULL_STATE_AMPLITUDES
            ]
            tensors = paired_evoked_tensors(model, inputs, impulses, rng_seed=SEEDS[0])

        alpha_rec: Dict[str, Any] = {"intact_th": {}, "state_th": {}}
        for bk, th_map in (("intact_th", intact_th), ("state_th", th_state)):
            for v in FULL_STATE_VARIANTS:
                rows = []
                for factor, tensor in zip(FULL_STATE_AMPLITUDES, tensors):
                    if bk == "state_th" and alpha == 1.0:
                        rows = alpha_rec["intact_th"][v]
                        break
                    pci_raw, rate = compute_casali_pci_with_thresholds(tensor, th_map[v], clip=False)
                    pci_clip = float(np.clip(pci_raw, 0.0, 1.0))
                    rows.append({
                        "amplitude_factor": factor,
                        "pci": pci_clip,
                        "pci_raw": pci_raw,
                        "activation_rate": rate,
                        "max_abs_evoked": float(np.abs(tensor).max()),
                    })
                alpha_rec[bk][v] = rows
        out["by_alpha"][a_key] = alpha_rec
    return out


def analyze_archived_qwen3_4b_npz() -> Dict[str, Any]:
    """Re-analyzes all 90 archived Qwen3-4B `.npz` records from PR #1 across threshold variants."""
    npz_dir = os.path.join(REPO_ROOT, "experiments", "results", "paired-response")
    files = sorted(glob.glob(os.path.join(npz_dir, "seed-*", "*.npz")))
    if not files:
        return {"n_records": 0, "note": "paired-response archive not found"}

    variants = ("global_p99", "per_layer_p99_all", "per_layer_p99_no_pos0", "per_cell_1x")
    by_alpha: Dict[float, Dict[str, List[Tuple[float, float, float, float]]]] = {}
    depth_ratios, pos0_max_ratios, pos0_p99_ratios = [], [], []
    zero_max_err = 0.0

    for path in files:
        meta_path = path[:-4] + ".json"
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        alpha = float(meta["alpha"])
        arrs = np.load(path)
        noise = np.abs(arrs["baseline_noise"].astype(np.float64))
        evoked = np.abs(arrs["matched_pulse"].astype(np.float64))
        evoked_zero = np.abs(arrs["matched_zero"].astype(np.float64))
        zero_max_err = max(zero_max_err, float(evoked_zero.max()))

        if alpha == 1.0:
            layer_max = noise.max(axis=1)
            depth_ratios.append(float(layer_max.max() / max(float(layer_max.min()), 1e-12)))
            pos0_max_ratios.append(float(noise[:, 0].max() / max(float(noise[:, 1:].max()), 1e-12)))
            pos0_p99_ratios.append(
                float(np.percentile(noise[:, 0], 99.0) / max(float(np.percentile(noise[:, 1:], 99.0)), 1e-12))
            )

        th_map = {
            "global_p99": _floor_scalar(float(np.percentile(noise, 99.0))),
            "per_layer_p99_all": compute_per_layer_thresholds(noise, 99.0, exclude_pos0=False),
            "per_layer_p99_no_pos0": compute_per_layer_thresholds(noise, 99.0, exclude_pos0=True),
            "per_cell_1x": np.where(noise <= 1e-9, 1e-4, noise),
        }
        slot = by_alpha.setdefault(alpha, {v: [] for v in variants})
        for v in variants:
            p_raw, rate = compute_casali_pci_with_thresholds(evoked, th_map[v], clip=False)
            p_clip = float(np.clip(p_raw, 0.0, 1.0))
            p_zero, _ = compute_casali_pci_with_thresholds(evoked_zero, th_map[v], clip=True)
            slot[v].append((p_clip, p_raw, rate, p_zero))

    alphas_desc = sorted(by_alpha.keys(), reverse=True)
    summary_by_variant: Dict[str, Any] = {}
    for v in variants:
        rows = []
        for a in alphas_desc:
            recs = by_alpha[a][v]
            p_clips = [r[0] for r in recs]
            p_raws = [r[1] for r in recs]
            rates = [r[2] for r in recs]
            p_zeros = [r[3] for r in recs]
            rows.append({
                "alpha": a,
                "n": len(recs),
                "pci_mean": float(np.mean(p_clips)),
                "pci_raw_mean": float(np.mean(p_raws)),
                "activation_rate_mean": float(np.mean(rates)),
                "nonzero_fraction": float(np.mean([x > 0.0 for x in p_clips])),
                "matched_zero_pci_max": float(max(p_zeros)),
            })
        pci_vals = [r["pci_mean"] for r in rows]
        rate_vals = [r["activation_rate_mean"] for r in rows]
        a_100 = rows[0]["pci_mean"]
        a_005 = next(r["pci_mean"] for r in rows if abs(r["alpha"] - 0.05) < 1e-9)
        summary_by_variant[v] = {
            "by_alpha": rows,
            "intact_nonzero_count": int(sum(1 for r in by_alpha[1.0][v] if r[0] > 0.0)),
            "intact_total": len(by_alpha[1.0][v]),
            "spearman_alpha_pci": _safe_spearman(alphas_desc, pci_vals),
            "spearman_alpha_p1": _safe_spearman(alphas_desc, rate_vals),
            "gap_1_minus_0.05": float(a_100 - a_005),
        }

    return {
        "n_records": len(files),
        "matrix_shape": list(noise.shape),
        "matched_zero_max_abs_evoked": zero_max_err,
        "intact_baseline_diagnostics": {
            "depth_max_ratio_mean": float(np.mean(depth_ratios)),
            "pos0_max_ratio_mean": float(np.mean(pos0_max_ratios)),
            "pos0_p99_ratio_mean": float(np.mean(pos0_p99_ratios)),
        },
        "note": (
            "Archived .npz files store a single intact baseline_noise realization per record, "
            "so per_layer_p99_all / per_layer_p99_no_pos0 are single-realization per-layer p99 "
            "thresholds; per_cell_1x uses baseline_noise cell-by-cell."
        ),
        "variants": summary_by_variant,
    }


def run_synthetic_finite_size_control(seed: int = 0) -> Dict[str, Any]:
    """
    Tests `pci_from_binary_matrix` across occupancy p1 on small transformer-sized grids:
      - `causal_wedge_growing`: contiguous causal response expanding from (pulse_layer, t_stim)
      - `causal_cone_random`  : random bits restricted to the downstream causal cone
      - `full_grid_random`    : i.i.d. random bits across the full (layers, tokens) grid
    """
    rng = np.random.default_rng(seed)
    shapes = [(12, 14), (24, 14), (36, 14)]
    target_p1s = [0.006, 0.012, 0.018, 0.025, 0.04, 0.06, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60]
    n_trials = 20
    out: Dict[str, Any] = {"target_p1s": target_p1s, "n_random_trials": n_trials, "shapes": {}}

    for n_layers, n_tok in shapes:
        total = n_layers * n_tok
        l0, t0 = PULSE_LAYER, max(3, n_tok // 3)
        # Rank cells in the causal cone by normalized Manhattan distance from (l0, t0)
        cone_cells = [
            ((l - l0) / max(1, n_layers - l0) + (t - t0) / max(1, n_tok - t0), l, t)
            for l in range(l0, n_layers)
            for t in range(t0, n_tok)
        ]
        cone_cells.sort()
        cone_coords = [(l, t) for _, l, t in cone_cells]
        cone_cap = len(cone_coords)

        rows = []
        for p1 in target_p1s:
            k = max(1, int(round(p1 * total)))
            # 1. Growing causal wedge (capped at full causal cone)
            k_cone = min(k, cone_cap)
            wedge = np.zeros((n_layers, n_tok), dtype=np.uint8)
            for l, t in cone_coords[:k_cone]:
                wedge[l, t] = 1
            wedge_pci = pci_from_binary_matrix(wedge, clip=True)
            wedge_raw = pci_from_binary_matrix(wedge, clip=False)
            wedge_p1 = float(wedge.mean())

            # 2. Random cells strictly inside the causal cone
            cone_rand_clip, cone_rand_raw = [], []
            for _ in range(n_trials):
                mat = np.zeros((n_layers, n_tok), dtype=np.uint8)
                chosen = rng.choice(cone_cap, size=k_cone, replace=False)
                for idx in chosen:
                    l, t = cone_coords[int(idx)]
                    mat[l, t] = 1
                cone_rand_clip.append(pci_from_binary_matrix(mat, clip=True))
                cone_rand_raw.append(pci_from_binary_matrix(mat, clip=False))

            # 3. Random cells across the full grid
            full_rand_clip, full_rand_raw = [], []
            for _ in range(n_trials):
                flat = np.zeros(total, dtype=np.uint8)
                flat[rng.choice(total, size=min(k, total), replace=False)] = 1
                mat = flat.reshape(n_layers, n_tok)
                full_rand_clip.append(pci_from_binary_matrix(mat, clip=True))
                full_rand_raw.append(pci_from_binary_matrix(mat, clip=False))

            rows.append({
                "target_p1": p1,
                "k_cells": k,
                "actual_p1_full": float(min(k, total) / total),
                "actual_p1_cone": wedge_p1,
                "causal_wedge_pci": wedge_pci,
                "causal_wedge_pci_raw": wedge_raw,
                "causal_cone_random_pci": float(np.mean(cone_rand_clip)),
                "causal_cone_random_pci_raw": float(np.mean(cone_rand_raw)),
                "full_grid_random_pci": float(np.mean(full_rand_clip)),
                "full_grid_random_pci_raw": float(np.mean(full_rand_raw)),
            })

        out["shapes"][f"{n_layers}x{n_tok}"] = {
            "total_cells": total,
            "causal_cone_cells": cone_cap,
            "causal_cone_fraction": float(cone_cap / total),
            "rows": rows,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--n-jitter", type=int, default=32)
    parser.add_argument("--n-jitter-full", type=int, default=16)
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--skip-full-state", action="store_true")
    parser.add_argument("--skip-qwen3-npz", action="store_true")
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    config = {
        "models": args.models,
        "device_preference": args.device,
        "prompts": [p["id"] for p in exp04.PROMPT_BATTERY],
        "alphas": ALPHAS,
        "impulse_seeds": SEEDS,
        "amplitude_factors": AMPLITUDE_FACTORS,
        "full_state_alphas": FULL_STATE_ALPHAS,
        "full_state_amplitudes": FULL_STATE_AMPLITUDES,
        "pulse_layer": PULSE_LAYER,
        "lesion": "residual damping, latter half of blocks",
        "jitter_rel": 0.01,
        "noise_seed": 999,
        "n_jitter": args.n_jitter,
        "n_jitter_full": args.n_jitter_full,
        "n_boot": args.n_boot,
        "boot_seed": 0,
        "synthetic_seed": 0,
        "significance_percentile": 99.0,
        "min_activation_rate": 0.015,
        "variants": VARIANT_ORDER,
    }
    record = new_run("EXP-27 compute_casali_pci sensitivity and threshold validation", __file__, config)
    record["environment"]["scipy"] = scipy.__version__
    t0 = time.time()

    record["results"]["synthetic_finite_size"] = run_synthetic_finite_size_control(seed=0)
    print("[EXP-27] synthetic finite-size control done", flush=True)

    if not args.skip_qwen3_npz:
        q3 = analyze_archived_qwen3_4b_npz()
        record["results"]["qwen3_4b_archived_npz"] = q3
        print(
            f"[EXP-27] Qwen3-4B archive ({q3['n_records']} npz): "
            f"depth_ratio={q3['intact_baseline_diagnostics']['depth_max_ratio_mean']:.1f}x "
            f"pos0_ratio={q3['intact_baseline_diagnostics']['pos0_max_ratio_mean']:.1f}x",
            flush=True,
        )
        for v, data in q3["variants"].items():
            print(
                f"  qwen3 {v:<22} intact_nz={data['intact_nonzero_count']}/{data['intact_total']} "
                f"rho(a,PCI)={data['spearman_alpha_pci']} gap(1-0.05)={data['gap_1_minus_0.05']:+.3f}",
                flush=True,
            )

    record["results"]["models"] = {}
    for model_id in args.models:
        tm = time.time()
        print(f"[EXP-27] loading {model_id} (prefer={args.device})...", flush=True)
        model, tokenizer, info = load_model(
            model_id, prefer=args.device, local_files_only=args.local_only
        )
        spec = resolve_architecture(model)
        lesion_layers = list(range(spec.n_layers // 2, spec.n_layers))

        sweep_2d = run_model_2d_sweep(
            model, tokenizer, spec, lesion_layers,
            n_jitter=args.n_jitter, n_boot=args.n_boot,
            noise_seed=999, boot_seed=0, percentile=99.0,
        )
        full_3d = None
        if not args.skip_full_state:
            print(f"[EXP-27] {model_id}: running 3D full hidden-state check...", flush=True)
            full_3d = run_model_3d_full_state_check(
                model, tokenizer, lesion_layers,
                n_jitter_full=args.n_jitter_full, n_boot=args.n_boot,
                noise_seed=999, boot_seed=0, percentile=99.0,
            )

        record["results"]["models"][model_id] = {
            "model_info": {
                "model_id": info.model_id,
                "device": info.device,
                "dtype": info.dtype,
                "n_params": info.n_params,
                "load_note": info.load_note,
                "n_layers": spec.n_layers,
                "d_model": spec.d_model,
                "lesion_layers": lesion_layers,
            },
            "sweep_2d": sweep_2d,
            "full_state_3d": full_3d,
            "elapsed_seconds": round(time.time() - tm, 1),
        }

        diag1 = sweep_2d["baseline_noise_diagnostics"]["1.00"]
        print(
            f"[EXP-27] {model_id} done in {time.time() - tm:.1f}s | "
            f"depth_p99_ratio={diag1['depth_p99_ratio']:.1f}x pos0_max_ratio={diag1['pos0_max_ratio']:.1f}x",
            flush=True,
        )
        for v in VARIANT_ORDER:
            s1 = sweep_2d["curve_summary"]["1.00"]["intact_th"][v]
            s05 = sweep_2d["curve_summary"]["0.05"]["state_th"][v]
            print(
                f"  {v:<22} a=1.00: onset={str(s1['onset_amplitude_50pct']):<5} "
                f"peak={s1['peak_pci']:.3f}@{s1['peak_amplitude']} end={s1['max_amp_pci']:.3f} "
                f"rho_p1={str(round(s1['spearman_amp_activation_rate'], 3)) if s1['spearman_amp_activation_rate'] is not None else 'None':<6} "
                f"pat={s1['pattern']} | "
                f"a=0.05(state): peak={s05['peak_pci']:.3f} end={s05['max_amp_pci']:.3f} pat={s05['pattern']}",
                flush=True,
            )

        del model, tokenizer
        free_memory()

    record["duration_seconds"] = round(time.time() - t0, 1)
    saved = save_run(record, "exp27_pci_sensitivity")
    print(f"[EXP-27] saved {saved} (total {record['duration_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
