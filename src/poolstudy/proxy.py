"""Raw RGB quality-control metrics and blue-excess staining proxy (exact Stage 01 formula)."""
from __future__ import annotations
import numpy as np


def rgb_blue_excess_metrics(rgb_uint8: np.ndarray) -> dict[str, float]:
    """Compute structural RGB QC ratios and the uncalibrated RGB blue-excess proxy."""
    a = np.asarray(rgb_uint8, dtype=np.float32) / 255.0
    mx, mn = a.max(axis=2), a.min(axis=2)
    b = a.mean(axis=2)
    sat = (mx - mn) / (mx + 1e-6)
    white = b >= 0.90
    dark = b <= 0.12
    tissue = (b < 0.90) & (sat > 0.05)
    artifact = (sat > 0.90) | (b < 0.03) | (b > 0.985)
    r, g, bl = a[..., 0], a[..., 1], a[..., 2]
    blue_excess = np.clip(bl - 0.5 * (r + g), 0.0, None)
    return {
        "tissue_ratio": float(tissue.mean()),
        "white_ratio": float(white.mean()),
        "dark_ratio": float(dark.mean()),
        "artifact_ratio": float(artifact.mean()),
        "blue_excess_proxy": float(blue_excess[tissue].mean()) if tissue.any() else 0.0,
    }


def passes_structural_qc(m: dict[str, float], tissue_min: float = 0.85,
                         white_max: float = 0.20, dark_max: float = 0.05,
                         artifact_max: float = 0.03) -> bool:
    return (
        m["tissue_ratio"] >= tissue_min
        and m["white_ratio"] <= white_max
        and m["dark_ratio"] <= dark_max
        and m["artifact_ratio"] <= artifact_max
    )


def passes_proxy_gate(m: dict[str, float], proxy_min: float = 0.02, **qc_kwargs) -> bool:
    return passes_structural_qc(m, **qc_kwargs) and (m["blue_excess_proxy"] >= proxy_min)
