"""Arrhenius time-temperature-superposition kinetics: fit accelerated-aging
degradation curves at multiple temperatures, extrapolate a service-life
timeline at field temperature, estimate time-to-threshold-failure.

Standard reliability-engineering method (the same logic behind ASTM D5870 /
G154-style accelerated weathering programs) — generic across polymers and
coatings, no material-specific data required.

Model:
    First-order property decay at a fixed temperature T:
        P(t) = P0 * exp(-k(T) * t)
    Arrhenius temperature dependence of the rate constant:
        k(T) = A * exp(-Ea / (R * T))      T in Kelvin, R = 8.314 J/mol/K

Fitting is two linear regressions (both exact/closed-form, no nonlinear
optimizer needed):
    1. Per temperature: ln(P/P0) = -k*t   -> slope gives k
    2. Across temperatures: ln(k) = ln(A) - (Ea/R)*(1/T) -> slope gives Ea, intercept gives A
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

R_GAS = 8.314462618  # J/(mol*K)


@dataclass
class ArrheniusFit:
    Ea_J_per_mol: float
    A: float
    r2: float
    k_by_temp: dict[float, float]  # temperature_K -> fitted k


def arrhenius_k(T_K: float, A: float, Ea_J_per_mol: float) -> float:
    """Rate constant at temperature T_K given Arrhenius parameters."""
    return A * np.exp(-Ea_J_per_mol / (R_GAS * T_K))


def fit_rate_constant(t: np.ndarray, P: np.ndarray, P0: float | None = None) -> tuple[float, float]:
    """Fit k from a single-temperature degradation curve via linear
    regression of ln(P/P0) vs t (slope = -k). Returns (k, r2)."""
    t = np.asarray(t, dtype=float)
    P = np.asarray(P, dtype=float)
    if P0 is None:
        P0 = P[np.argmin(t)]
    y = np.log(P / P0)
    mask = np.isfinite(y) & np.isfinite(t)
    t, y = t[mask], y[mask]
    slope, intercept = np.polyfit(t, y, 1)
    pred = slope * t + intercept
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return -slope, float(r2)


def fit_arrhenius(temps_K: np.ndarray, ks: np.ndarray) -> ArrheniusFit:
    """Fit Ea and A from rate constants measured at >=2 temperatures via
    linear regression of ln(k) vs 1/T."""
    temps_K = np.asarray(temps_K, dtype=float)
    ks = np.asarray(ks, dtype=float)
    if len(temps_K) < 2:
        raise ValueError("Need rate constants at >=2 temperatures to fit Arrhenius parameters")

    x = 1.0 / temps_K
    y = np.log(ks)
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0

    Ea = -slope * R_GAS
    A = float(np.exp(intercept))
    return ArrheniusFit(
        Ea_J_per_mol=float(Ea), A=A, r2=float(r2),
        k_by_temp=dict(zip(temps_K.tolist(), ks.tolist())),
    )


def extrapolate_timeline(fit: ArrheniusFit, T_field_K: float, t: np.ndarray, P0: float = 1.0) -> np.ndarray:
    """Predicted property value P(t) at the field temperature, using the
    fitted Arrhenius parameters."""
    k_field = arrhenius_k(T_field_K, fit.A, fit.Ea_J_per_mol)
    return P0 * np.exp(-k_field * np.asarray(t, dtype=float))


def time_to_threshold(fit: ArrheniusFit, T_field_K: float, threshold_frac: float, P0: float = 1.0) -> float:
    """Time (same units as the input t) for P(t)/P0 to fall to
    `threshold_frac` at the field temperature."""
    if not (0.0 < threshold_frac < 1.0):
        raise ValueError("threshold_frac must be in (0, 1)")
    k_field = arrhenius_k(T_field_K, fit.A, fit.Ea_J_per_mol)
    return -np.log(threshold_frac) / k_field


def bootstrap_time_to_threshold(
    temps_K: np.ndarray, ks: np.ndarray, T_field_K: float, threshold_frac: float,
    n_boot: int = 2000, seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap confidence interval on time-to-threshold by resampling
    residuals of the ln(k) vs 1/T regression and refitting. Returns
    (point_estimate, lo_2.5pct, hi_97.5pct)."""
    temps_K = np.asarray(temps_K, dtype=float)
    ks = np.asarray(ks, dtype=float)
    fit = fit_arrhenius(temps_K, ks)
    point = time_to_threshold(fit, T_field_K, threshold_frac)

    x = 1.0 / temps_K
    y = np.log(ks)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)

    rng = np.random.default_rng(seed)
    boot_times = []
    for _ in range(n_boot):
        resampled_resid = rng.choice(resid, size=len(resid), replace=True)
        y_boot = slope * x + intercept + resampled_resid
        k_boot = np.exp(y_boot)
        try:
            fit_boot = fit_arrhenius(temps_K, k_boot)
            boot_times.append(time_to_threshold(fit_boot, T_field_K, threshold_frac))
        except (ValueError, FloatingPointError):
            continue

    boot_times = np.array(boot_times)
    boot_times = boot_times[np.isfinite(boot_times)]
    lo, hi = np.percentile(boot_times, [2.5, 97.5]) if len(boot_times) else (np.nan, np.nan)
    return float(point), float(lo), float(hi)
