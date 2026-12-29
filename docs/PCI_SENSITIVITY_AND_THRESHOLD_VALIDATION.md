# Validation of `compute_casali_pci` sensitivity and threshold variants (EXP-27)

> **Scope and framing.** All scores reported here are descriptive Lempel-Ziv complexity
> statistics of paired impulse-evoked perturbation patterns (`docs/METRIC_REFRAME.md`).
> Nothing in this report claims that `PCI_LLM` measures information integration,
> consciousness, or a clinical coma state.

## Summary conclusion (Issue #5)

1. **Detection sensitivity (nonzero score on a real perturbation vs exact zero at amplitude 0):**
   - **Conditional yes, dependent on threshold rule and model architecture.**
   - Under the paired contrast (`src/metrics/evoked.py`), a zero-amplitude impulse yields
     exact `0.0` evoked response, `0.0` activation rate, and `0.0` PCI in every tested model,
     damping level, seed, and threshold variant (both 2D layer-by-token norms and 3D full
     hidden states, plus all 90 archived Qwen3-4B records).
   - The repository default **`global_p99`** threshold detects medium-to-large pulses
     (`>= 0.1x-0.5x` intact block-3 norm) on small models (`gpt2`, `EleutherAI/pythia-160m`,
     `Qwen/Qwen2.5-0.5B`), but **fails completely (`0/9` intact nonzero) on archived
     `Qwen/Qwen3-4B`** because baseline jitter noise grows `101.7x` across depth and carries
     a `6.8x` (`p99` ratio `8.5x`) outlier at unpulsed token position `0`.
   - Switching to a per-layer threshold that **excludes unpulsed token position `0`**
     (`bootstrap_max_no_pos0`, `per_layer_p99_no_pos0`, or `per_cell_p99`) restores `9/9`
     intact detections on archived Qwen3-4B, lowers detection onset `6x-15x` on RoPE models
     (`pythia-160m`, `Qwen2.5-0.5B`), and prevents the complete `0.000` collapse that
     `bootstrap_max_all` suffers on full 3D hidden states of Pythia-160M and Qwen2.5-0.5B.

2. **Graded sensitivity to impulse amplitude (does any threshold yield a graded index instead of all-zero scores or a cliff?):**
   - **No.** None of the five tested threshold rules (`global_p99`, `per_layer_p99`,
     `bootstrap_max_all`, `bootstrap_max_no_pos0`, `per_cell_p99`) produces a model-robust,
     graded monotone response to impulse strength across intact and damped conditions, in
     either 2D norms or 3D full hidden states.
   - Binarized **activation rate `p1`** IS strongly graded and monotone with impulse
     amplitude (`Spearman(amp, p1) = +0.96 to +1.00` intact across all 15 model-by-threshold
     combinations).
   - **`compute_casali_pci` itself is NOT graded-monotone**: once `p1` crosses the
     `min_activation_rate = 0.015` floor, PCI jumps abruptly (`+0.24` to `+0.64` in one
     grid step) and then either flattens into a cliff plateau or follows an **inverted-U**,
     *decreasing* as stronger impulses fill more of the downstream causal cone (e.g., on
     intact GPT-2, PCI drops by `0.36-0.50` from its `0.05x-0.25x` peak to `10.0x` across
     all five variants).

3. **Resolution of the Qwen3-4B outlier and unified finite-size mechanism:**
   - Re-analyzing all 90 archived Qwen3-4B `.npz` records shows that the positive damping
     slope previously noted under `per_layer_p99` (`Spearman(alpha, PCI) = +0.644`,
     `gap(1-0.05) = +0.398`) is a `pos=0` threshold-cliff artifact: `pos=0` inflates every
     layer's threshold so `p1` hovers at `0.014-0.035` for `alpha >= 0.30` and falls below
     `0.015` at `alpha <= 0.20`. Excluding strictly unpulsed `pos=0` (`per_layer_p99_no_pos0`)
     flips Qwen3-4B to **`Spearman(alpha, PCI) = -0.564`, `gap(1-0.05) = -0.127`**
     (`per_cell_1x`: `-0.430`, `-0.046`), aligning all four tested models in the same negative
     damping direction.
   - A synthetic finite-size geometry control (`12x14`, `24x14`, `36x14`) proves that Casali
     normalization on small causal cones (`c / (L * H(p1) / log2(L))` with a `0.015` cutoff)
     inherently peaks just above `p1 = 0.015` and falls monotonically as a contiguous causal
     wedge expands (`1.000 -> 0.177` on `12x14`; `0.689 -> 0.147` on `36x14`). The same
     geometry explains both the inverted-U amplitude curve and the negative damping slope.

---

## Experimental protocol and provenance

- **Script:** `experiments/27_pci_sensitivity_and_thresholds.py`
- **Machine-readable record:** `experiments/results/run_exp27_pci_sensitivity_8159ebd1-b5b1-4fe2-8f46-b8646584680b.json` (unedited output)
- **Figures:** generated directly from the JSON record via `scripts/make_figures.py`
- **Environment:** Python `3.12.12`, PyTorch `2.16.0+cu132` (CPU `float32`, 4 threads),
  Transformers `5.27.1`, NumPy `2.6.0`, SciPy `1.18.1`; total wall time `335.3 s`.
- **Models:** `gpt2` (`12L, d=768`), `EleutherAI/pythia-160m` (`12L, d=768`),
  `Qwen/Qwen2.5-0.5B` (`24L, d=896`), plus offline re-analysis of all 90 archived
  `Qwen/Qwen3-4B` (`36L`) paired-response `.npz` files from PR #1.
- **Protocol:** Canonical 3-prompt battery (`experiments/04_rigorous_comabench_suite.py`),
  4 residual damping levels on the latter half of blocks (`alpha in {1.00, 0.70, 0.30, 0.05}`),
  3 impulse seeds (`[42, 123, 999]`), pulse injected after block `3` at token `max(3, T // 3)`
  with 13 amplitude factors `[0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.5, 5.0, 10.0]`
  times the mean intact block-3 norm.
- **Baseline realizations and threshold variants (`significance_percentile = 99.0`,
  `jitter_rel = 0.01`, `noise_seed = 999`, `K = 32` realizations in 2D, `K = 16` in 3D,
  `n_boot = 500`, `boot_seed = 0`):**
  1. `global_p99`: repository default single scalar 99th percentile on realization 0.
  2. `per_layer_p99`: per-layer 99th percentile across `K` realizations and all tokens.
  3. `bootstrap_max_all`: Casali et al. (2013) per-layer bootstrap max-statistic across all tokens.
  4. `bootstrap_max_no_pos0`: same bootstrap max-statistic excluding unpulsed token position `0`.
  5. `per_cell_p99`: per-`(layer, token)` 99th percentile across `K` realizations.

Every 2D amplitude sweep is scored against both the **intact** baseline (`intact_th`, matching
PR #1) and the **state-matched** baseline under the active lesion (`state_th`), recording both
clipped `PCI` and unclipped `PCI_raw`.

---

## 1. Baseline noise heterogeneity across depth and token position `0`

Before inspecting PCI curves, the jitter baseline itself reveals why a pooled global threshold
and an unfiltered max-statistic behave inconsistently across architectures:

| Model | `alpha = 1.00` depth p99 ratio (max / min layer) | `alpha = 1.00` `pos=0` / `pos>=1` max ratio | `alpha = 1.00` `pos=0` / `pos>=1` p99 ratio | `alpha = 0.05` depth p99 ratio | `alpha = 0.05` `pos=0` / `pos>=1` max ratio |
|---|---:|---:|---:|---:|---:|
| `gpt2` (12L) | `3.0x` | `0.6x` | `1.0x` | `20.5x` | `1.4x` |
| `EleutherAI/pythia-160m` (12L) | `6.6x` | `1.7x` | `5.0x` | `125.1x` | `5.0x` |
| `Qwen/Qwen2.5-0.5B` (24L) | `28.9x` | `7.0x` | `12.5x` | `421.3x` | `23.5x` |
| `Qwen/Qwen3-4B` (36L archive, max ratio) | `101.7x` | `6.8x` | `8.5x` | n/a (intact baseline stored) | n/a |

In RoPE/RMSNorm models (`Qwen2.5-0.5B`, `Qwen3-4B`) and damped late blocks, hidden-state norms
vary by 1 to 2.5 orders of magnitude across depth, and token position `0` acts as a massive
attention-sink outlier even though the causal impulse at `t_stim >= 4` can never reach `pos=0`
(`evoked[:, 0] == 0` identically). Pooling across layers (`global_p99`) lets deep-layer `pos=0`
noise blind shallower layers; taking a per-layer max over all tokens (`bootstrap_max_all`) still
lets `pos=0` inflate every layer's cutoff.

---

## 2. 2D score vs impulse amplitude (intact and damped)

![EXP-27 intact 2D PCI and activation rate p1 vs impulse amplitude](figures/exp27_pci_vs_amplitude.png)

### Intact models (`alpha = 1.00`, mean over 3 prompts x 3 seeds)

| Model | Threshold variant | Onset (`>=50%` nz) | `a=0` | `a=0.05` | `a=0.1` | `a=0.25` | `a=0.5` | `a=1.0` | `a=2.5` | `a=10.0` | Peak (at amp) | Post-peak drop | `rho(a, PCI)` | `rho(a, p1)` | Shape |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `gpt2` | `global_p99` | `0.1` | `0.00` | `0.33` | `0.52` | `0.66` | `0.52` | `0.37` | `0.30` | `0.24` | `0.662 (0.25)` | `0.424` | `+0.26` | `+0.99` | inverted-U |
| `gpt2` | `per_layer_p99` | `0.05` | `0.00` | `0.53` | `0.59` | `0.57` | `0.42` | `0.34` | `0.25` | `0.23` | `0.588 (0.10)` | `0.360` | `+0.17` | `+0.99` | inverted-U |
| `gpt2` | `bootstrap_max_all` | `0.1` | `0.00` | `0.11` | `0.68` | `0.60` | `0.50` | `0.38` | `0.30` | `0.24` | `0.675 (0.10)` | `0.433` | `+0.40` | `+0.99` | inverted-U |
| `gpt2` | `bootstrap_max_no_pos0` | `0.1` | `0.00` | `0.21` | `0.66` | `0.57` | `0.44` | `0.34` | `0.26` | `0.22` | `0.661 (0.10)` | `0.437` | `+0.41` | `+0.99` | inverted-U |
| `gpt2` | `per_cell_p99` | `0.05` | `0.00` | `0.71` | `0.58` | `0.46` | `0.36` | `0.27` | `0.23` | `0.22` | `0.714 (0.05)` | `0.498` | `-0.09` | `+1.00` | inverted-U |
| `pythia-160m` | `global_p99` | `0.5` | `0.00` | `0.00` | `0.00` | `0.33` | `0.42` | `0.65` | `0.63` | `0.61` | `0.653 (1.00)` | `0.044` | `+0.83` | `+0.96` | plateau |
| `pythia-160m` | `per_layer_p99` | `1.0` | `0.00` | `0.00` | `0.00` | `0.00` | `0.33` | `0.66` | `0.62` | `0.65` | `0.661 (1.00)` | `0.009` | `+0.86` | `+0.96` | cliff |
| `pythia-160m` | `bootstrap_max_all` | `1.5` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `0.19` | `0.61` | `0.63` | `0.659 (1.50)` | `0.029` | `+0.85` | `+0.96` | cliff |
| `pythia-160m` | `bootstrap_max_no_pos0` | `0.25` | `0.00` | `0.00` | `0.00` | `0.64` | `0.64` | `0.58` | `0.61` | `0.61` | `0.637 (0.25)` | `0.032` | `+0.67` | `+0.96` | cliff |
| `pythia-160m` | `per_cell_p99` | `0.25` | `0.00` | `0.00` | `0.33` | `0.60` | `0.59` | `0.64` | `0.61` | `0.56` | `0.643 (1.00)` | `0.080` | `+0.69` | `+0.98` | inverted-U |
| `Qwen2.5-0.5B` | `global_p99` | `0.25` | `0.00` | `0.00` | `0.00` | `0.47` | `0.45` | `0.32` | `0.32` | `0.34` | `0.465 (0.25)` | `0.121` | `+0.70` | `+0.96` | inverted-U |
| `Qwen2.5-0.5B` | `per_layer_p99` | `0.25` | `0.00` | `0.00` | `0.00` | `0.52` | `0.33` | `0.35` | `0.36` | `0.38` | `0.518 (0.25)` | `0.139` | `+0.80` | `+0.99` | inverted-U |
| `Qwen2.5-0.5B` | `bootstrap_max_all` | `1.5` | `0.00` | `0.00` | `0.00` | `0.11` | `0.41` | `0.36` | `0.38` | `0.37` | `0.415 (0.50)` | `0.044` | `+0.81` | `+0.98` | cliff |
| `Qwen2.5-0.5B` | `bootstrap_max_no_pos0` | `0.1` | `0.00` | `0.08` | `0.32` | `0.31` | `0.34` | `0.39` | `0.37` | `0.37` | `0.391 (1.50)` | `0.018` | `+0.86` | `+0.99` | graded (intact only) |
| `Qwen2.5-0.5B` | `per_cell_p99` | `0.05` | `0.00` | `0.35` | `0.31` | `0.33` | `0.30` | `0.31` | `0.33` | `0.32` | `0.348 (0.05)` | `0.028` | `+0.49` | `+1.00` | cliff |

Key observations across the 2D intact and damped sweeps:
- **Activation rate `p1` tracks impulse amplitude cleanly (`rho = +0.96 to +1.00`)**, whereas
  **PCI does not**. In 14 of 15 intact model-by-threshold combinations, PCI jumps at onset and
  either plateaus or drops substantially as amplitude rises.
- The single intact exception (`Qwen2.5-0.5B` with `bootstrap_max_no_pos0`, rising gently from
  `0.08` at `0.05x` to `0.391` at `1.5x` and `0.373` at `10x`) does **not** hold under damping
  (at `alpha = 0.30` intact threshold it peaks at `0.618@0.5x` and drops to `0.464@10x`; at
  `alpha = 0.05` state threshold it peaks at `0.653@0.25x` and drops to `0.562@10x`) and does
  **not** hold on 3D full hidden states (`0.221@1.0x -> 0.115@2.5x -> 0.048@10x`).
- **Under residual damping (`alpha in {1.00, 0.70, 0.30, 0.05}`) at canonical `2.5x` amplitude**,
  **all 30 `(3 models x 5 variants x 2 baseline kinds)` combinations** show a negative damping
  gap (`PCI(1.00) - PCI(0.05) < 0`) and negative `Spearman(alpha, PCI)` (ranging from `-0.32`
  to `-1.00`), reproducing `docs/METRIC_REFRAME.md` across every tested threshold variant.

---

## 3. Damped 2D sweeps and full 3D hidden-state check

![EXP-27 damped 2D sweeps and full 3D hidden-state PCI](figures/exp27_damped_and_3d.png)

To verify that non-monotonicity and `pos=0` sensitivity are not artifacts of reducing hidden
vectors to L2 norms, we ran the faithful 3D `[layers, tokens, d_model]` pipeline on
`domain_a_consciousness` (seed `42`, `K = 16` full-state jitter realizations, `n_boot = 500`):

| Model (3D shape) | Condition | Variant | `a=0` | `a=0.05` | `a=0.25` | `a=1.0` | `a=2.5` | `a=10.0` | `p1` at `a=10.0` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gpt2` (`12x14x768`) | `a=1.00` intact th | `global_p99` | `0.000` | `0.000` | `0.476` | `0.561` | `0.458` | `0.396` | `0.361` |
| `gpt2` (`12x14x768`) | `a=1.00` intact th | `bootstrap_max_all` | `0.000` | `0.000` | `0.000` | `0.492` | `0.307` | `0.235` | `0.059` |
| `gpt2` (`12x14x768`) | `a=1.00` intact th | `bootstrap_max_no_pos0` | `0.000` | `0.000` | `0.548` | `0.402` | `0.529` | `0.537` | `0.143` |
| `pythia-160m` (`12x14x768`) | `a=1.00` intact th | `global_p99` | `0.000` | `0.000` | `0.000` | `0.319` | `0.243` | `0.290` | `0.082` |
| `pythia-160m` (`12x14x768`) | `a=1.00` intact th | `bootstrap_max_all` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.008` |
| `pythia-160m` (`12x14x768`) | `a=1.00` intact th | `bootstrap_max_no_pos0` | `0.000` | `0.000` | `0.000` | `0.000` | `0.363` | `0.166` | `0.050` |
| `Qwen2.5-0.5B` (`24x14x896`) | `a=1.00` intact th | `global_p99` | `0.000` | `0.000` | `0.436` | `0.302` | `0.275` | `0.274` | `0.098` |
| `Qwen2.5-0.5B` (`24x14x896`) | `a=1.00` intact th | `bootstrap_max_all` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.008` |
| `Qwen2.5-0.5B` (`24x14x896`) | `a=1.00` intact th | `bootstrap_max_no_pos0` | `0.000` | `0.000` | `0.000` | `0.221` | `0.115` | `0.048` | `0.061` |

Two results stand out in 3D:
1. **`bootstrap_max_all` fails completely (`0.000` at every amplitude up to `10x`, both intact
   and damped) on Pythia-160M and Qwen2.5-0.5B**, because taking the layer-wise maximum across
   all `(token, d_model)` entries includes the massive `pos=0` attention sink, capping `p1 <= 0.008`
   (below the `0.015` floor).
2. **Excluding `pos=0` (`bootstrap_max_no_pos0`) restores 3D detection in all three models**,
   but the curves remain sharply non-monotone (`pythia-160m`: `0.363 -> 0.166`;
   `Qwen2.5-0.5B`: `0.221 -> 0.115 -> 0.048`).

---

## 4. Resolving the archived Qwen3-4B outlier and finite-size geometry mechanism

![EXP-27 archived Qwen3-4B re-analysis and synthetic finite-size geometry control](figures/exp27_qwen3_and_finite_size.png)

### Archived Qwen3-4B (`90` `.npz` records, `36 x 14` matrices, PR #1)

| Threshold variant | Intact nonzero | `a=1.00` | `a=0.70` | `a=0.40` | `a=0.20` | `a=0.05` | `a=0.00` | `gap(1-0.05)` | `Spearman(a, PCI)` | `Spearman(a, p1)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `global_p99` | `0/9` | `0.000` (`p1=0.000`) | `0.042` (`0.003`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `+0.000` | `+0.290` | `+0.365` |
| `per_layer_p99_all` | `5/9` | `0.398` (`0.014`) | `0.580` (`0.035`) | `0.565` (`0.028`) | `0.000` (`0.007`) | `0.000` (`0.004`) | `0.000` (`0.004`) | `+0.398` | `+0.644` | `+0.693` |
| `per_layer_p99_no_pos0` | `9/9` | `0.200` (`0.260`) | `0.243` (`0.365`) | `0.167` (`0.392`) | `0.244` (`0.305`) | `0.327` (`0.153`) | `0.331` (`0.089`) | `-0.127` | `-0.564` | `+0.418` |
| `per_cell_1x` | `9/9` | `0.209` (`0.404`) | `0.221` (`0.454`) | `0.202` (`0.469`) | `0.207` (`0.411`) | `0.255` (`0.240`) | `0.282` (`0.154`) | `-0.046` | `-0.430` | `+0.467` |

Because each archived `.npz` stores one intact `baseline_noise` matrix, `per_layer_p99_all` and
`per_layer_p99_no_pos0` use single-realization per-layer 99th percentiles. Removing the single
unpulsed column `pos=0` moves intact detection from `0/9` (`global_p99`) and `5/9`
(`per_layer_p99_all`) to `9/9`, eliminates the cliff at `alpha <= 0.20`, and flips the damping
slope from `+0.644` to `-0.564`, confirming the diagnosis in `docs/METRIC_REFRAME.md` that the
Qwen3-4B positive slope was a confounded cliff outlier rather than a scale turnaround.

### Synthetic finite-size geometry control

On small transformer-sized grids (`12x14`, `24x14`, `36x14`), a causal impulse after layer `3`
at token `4` can only activate cells inside the downstream causal cone (`53.6%-65.5%` of the
grid). Ordering cells by distance from `(3, 4)` to model a smooth causal wedge expanding with
impulse amplitude gives:

| Target `p1` | `12x14` wedge PCI (`raw`) | `24x14` wedge PCI | `36x14` wedge PCI | `24x14` full-grid random PCI (`raw`) |
|---:|---:|---:|---:|---:|
| `0.012` | `0.000 (0.000)` | `0.000` | `0.000` | `0.000 (0.000)` |
| `0.018` | `1.000 (1.702)` | `0.966` | `0.689` | `1.000 (1.459)` |
| `0.040` | `1.000 (1.233)` | `0.634` | `0.444` | `0.990 (1.158)` |
| `0.100` | `0.745 (0.745)` | `0.423` | `0.305` | `0.998 (1.112)` |
| `0.200` | `0.606 (0.606)` | `0.381` | `0.271` | `0.999 (1.102)` |
| `0.400` | `0.454 (0.454)` | `0.309` | `0.238` | `1.000 (1.098)` |
| `0.500` | `0.308 (0.308)` | `0.250` | `0.196` | `1.000 (1.101)` |
| `0.600` | `0.177 (0.177)` | `0.154` | `0.147` | `1.000 (1.095)` |

This isolates the exact mathematical cause of both empirical behaviors:
1. Below `p1 = 0.015`, the hard activation floor outputs `0.000`.
2. Immediately above `p1 = 0.015`, the asymptotic Casali normalizer `c_max = L * H(p1) / log2(L)`
   is very small relative to finite-size LZ76 phrase overhead `c`, creating an abrupt jump to
   `0.69-1.00` (with unclipped values up to `1.70` on `12x14`).
3. As a contiguous causal wedge expands (`p1` rising from `0.02` toward `0.50`), binary entropy
   `H(p1)` approaches `1.0 bit` while the contiguous block remains highly compressible, driving
   `PCI` downward. Consequently, stronger impulses (larger `p1`) lower `PCI` after onset, and
   residual damping (smaller `p1`, until crossing `0.015`) raises `PCI`.

---

## Practical guidance for future experiments in this repository

- Keep `compute_casali_pci` strictly as a **descriptive perturbation compressibility statistic**
  (`docs/METRIC_REFRAME.md`). Do not use it as a monotone proxy for impulse strength,
  information integration, or consciousness.
- Whenever reporting binarized perturbation scores on modern transformers, **always report the
  activation rate `p1` and unclipped `PCI_raw` alongside clipped `PCI`**, and use a per-layer
  threshold that excludes unpulsed `pos=0` (`compute_bootstrap_max_thresholds(..., exclude_pos0=True)`
  or `compute_per_cell_thresholds`) so depth scaling and attention-sink outliers do not silently
  blind detection.

## Reproduction

```bash
python experiments/27_pci_sensitivity_and_thresholds.py --device cpu --num-threads 4
python -c "import scripts.make_figures as mf; mf.fig_exp27()"
pytest tests/test_pci.py tests/test_evoked.py -v
```
