# Claim ledger

Each scientific claim, its evidence, and its current status. Update when a claim is
reproduced, retracted, or superseded. Status: **supported** / **historical** / **retracted** / **open**.

| Claim | Evidence | Status | Note |
|---|---|---|---|
| Paired contrast `H_{a,0} - H_{a,d}` isolates the impulse response | PR #1, 90 records, recomputed from `.npz` | supported | `matched_zero == 0`; see handoff `verify_records.py` |
| Old contrast `H_{a,d} - H_{1,0}` mixes lesion effect into "complexity" | PR #1 `summary.csv` (α<1 gives nonzero `unmatched_zero`) | supported | corrected by PR #1 |
| `compute_casali_pci` detects real perturbations at this scale | EXP-27 (`experiments/27_pci_sensitivity_and_thresholds.py`, `run_exp27_pci_sensitivity_8159ebd1-b5b1-4fe2-8f46-b8646584680b.json`, `docs/PCI_SENSITIVITY_AND_THRESHOLD_VALIDATION.md`): 3 models (`gpt2`, `pythia-160m`, `Qwen2.5-0.5B`) across 13 amplitudes (including 0) x 4 alphas x 5 thresholds (2D + 3D) + 90 archived Qwen3-4B `.npz` records + synthetic finite-size control | **partially supported (detection only; non-graded)** | Exact zero at `amp=0` everywhere; `global_p99` fails on Qwen3-4B (`0/9` intact) due to `101.7x` depth scaling and `6.8x` unpulsed `pos=0` sink, and 3D `bootstrap_max_all` collapses to `0.0` on Pythia-160M and Qwen2.5-0.5B. Excluding `pos=0` (`bootstrap_max_no_pos0` / `per_layer_p99_no_pos0` / `per_cell_p99`) restores `9/9` Qwen3-4B detection and flips its damping slope negative (`rho=-0.56`), but **no threshold gives a graded monotone response to impulse strength**: `p1` rises monotonically (`rho=0.96-1.00`), while PCI exhibits a `0.015` onset cliff and inverted-U downturn driven by finite-size causal-wedge geometry. Remains a descriptive statistic only. |
| README dose-response PCI table (Pythia-160M, "Casali cutoff") | generated with old contrast | **historical** | regenerate or label; tag `v0.3-comabench` |
| Adapted PCI (`PCI_LLM`) measures information integration / consciousness and is high when intact, low in "coma" | faithful pipeline (paired contrast + per-source bootstrap, full hidden states) on GPT-2, Qwen2.5-0.5B, Qwen2.5-1.5B: `Spearman(α,PCI)` = −0.57 / −0.83 / −0.97; `gap(1−0.05)` < 0 in all three | **retracted** | direction reverses; score *increases* under damping. See `docs/METRIC_REFRAME.md` |
| `PCI_LLM` is a descriptive Lempel-Ziv complexity of the paired evoked (layer × token) pattern | same runs; Casali normalization unchanged; Qwen3-4B per-layer outlier is confounded | **supported (descriptive only)** | reframed claim; no integration/consciousness interpretation |
| In-silico coma induction reproduces clinical PCI threshold | depends on the retracted claim above | **retracted** | the metric does not move in the clinical direction |
