"""
Information-theoretic, complexity, and criticality metrics for Project Sleeping LLM.
"""

from src.metrics.pci import (
    compute_bootstrap_max_thresholds,
    compute_casali_pci,
    compute_casali_pci_with_thresholds,
    compute_evoked_response,
    compute_pci,
    compute_per_cell_thresholds,
    compute_per_layer_thresholds,
    pci_from_binary_matrix,
)
from src.metrics.criticality import (
    compute_layer_branching_ratios,
    compute_temporal_branching_ratio,
    compute_criticality_index,
    classify_dynamical_regime,
    compute_participation_ratio
)

__all__ = [
    "compute_bootstrap_max_thresholds",
    "compute_casali_pci",
    "compute_casali_pci_with_thresholds",
    "compute_pci",
    "compute_evoked_response",
    "compute_per_cell_thresholds",
    "compute_per_layer_thresholds",
    "pci_from_binary_matrix",
    "compute_layer_branching_ratios",
    "compute_temporal_branching_ratio",
    "compute_criticality_index",
    "classify_dynamical_regime",
    "compute_participation_ratio"
]
