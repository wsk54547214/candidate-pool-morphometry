"""Clean standalone toolkit for candidate-field selection and spatial sampling evaluation."""
from .proxy import rgb_blue_excess_metrics, passes_structural_qc, passes_proxy_gate
from .pools import make_controlled_quota_pool, make_actual_gate_pools
from .sampling import (
    sample_random, sample_maximin, sample_quota_matched,
    mean_p90_nn_distance, serpentine_order, exact_circular_systematic,
)
from .endpoint import field_iqr_log_area, patient_mae, strategy_gap, interaction_j
from .reference import weighted_median, build_reference_lattice
from .inference import source_standardized_bootstrap, frozen_confirmation_bootstrap, holm_adjust
from .decomposition import msd_decompose, gate_ladder_decompose

__all__ = [
    "rgb_blue_excess_metrics", "passes_structural_qc", "passes_proxy_gate",
    "make_controlled_quota_pool", "make_actual_gate_pools",
    "sample_random", "sample_maximin", "sample_quota_matched", "mean_p90_nn_distance",
    "serpentine_order", "exact_circular_systematic",
    "field_iqr_log_area", "patient_mae", "strategy_gap", "interaction_j",
    "weighted_median", "build_reference_lattice",
    "source_standardized_bootstrap", "frozen_confirmation_bootstrap", "holm_adjust",
    "msd_decompose", "gate_ladder_decompose",
]
