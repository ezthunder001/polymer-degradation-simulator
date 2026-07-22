import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from kinetics import (
    arrhenius_k, fit_rate_constant, fit_arrhenius,
    extrapolate_timeline, time_to_threshold, bootstrap_time_to_threshold,
)


def test_arrhenius_k_increases_with_temperature():
    # Higher temperature must always give a faster rate constant (Ea > 0).
    k_low = arrhenius_k(300.0, A=1e10, Ea_J_per_mol=90_000)
    k_high = arrhenius_k(350.0, A=1e10, Ea_J_per_mol=90_000)
    assert k_high > k_low


def test_fit_rate_constant_recovers_known_k_noiseless():
    # Analytic identity: a noiseless exponential decay must recover its
    # exact generating k, R^2 = 1.
    k_true = 0.003
    t = np.linspace(0, 400, 20)
    P = 100.0 * np.exp(-k_true * t)
    k_fit, r2 = fit_rate_constant(t, P, P0=100.0)
    assert abs(k_fit - k_true) < 1e-9
    assert r2 > 0.9999


def test_fit_arrhenius_recovers_known_ground_truth_noiseless():
    # The core honesty check: generate noiseless multi-temperature data from
    # a KNOWN (Ea, A), fit it back, and require near-exact recovery.
    Ea_true, A_true = 95_000.0, 3.5e10
    temps_K = np.array([70, 85, 100.0]) + 273.15
    ks_true = np.array([arrhenius_k(T, A_true, Ea_true) for T in temps_K])

    fit = fit_arrhenius(temps_K, ks_true)
    assert abs(fit.Ea_J_per_mol - Ea_true) / Ea_true < 1e-6
    assert abs(fit.A - A_true) / A_true < 1e-3
    assert fit.r2 > 0.9999


def test_extrapolate_timeline_matches_analytic_first_order_decay():
    Ea_true, A_true = 95_000.0, 3.5e10
    temps_K = np.array([70, 100.0]) + 273.15
    ks_true = np.array([arrhenius_k(T, A_true, Ea_true) for T in temps_K])
    fit = fit_arrhenius(temps_K, ks_true)

    T_field_K = 25.0 + 273.15
    t = np.array([0.0, 1000.0, 5000.0])
    P = extrapolate_timeline(fit, T_field_K, t, P0=100.0)
    k_field = arrhenius_k(T_field_K, fit.A, fit.Ea_J_per_mol)
    expected = 100.0 * np.exp(-k_field * t)
    assert np.allclose(P, expected)
    assert P[0] == 100.0  # t=0 must equal P0 exactly


def test_time_to_threshold_monotonic_in_threshold():
    Ea_true, A_true = 95_000.0, 3.5e10
    temps_K = np.array([70, 100.0]) + 273.15
    ks_true = np.array([arrhenius_k(T, A_true, Ea_true) for T in temps_K])
    fit = fit_arrhenius(temps_K, ks_true)
    T_field_K = 25.0 + 273.15

    # A stricter (lower) threshold must take longer to reach.
    t_loose = time_to_threshold(fit, T_field_K, threshold_frac=0.90)
    t_strict = time_to_threshold(fit, T_field_K, threshold_frac=0.50)
    assert t_strict > t_loose


def test_bootstrap_ci_contains_point_estimate():
    Ea_true, A_true = 95_000.0, 3.5e10
    temps_K = np.array([70, 85, 100.0]) + 273.15
    rng = np.random.default_rng(3)
    ks_noisy = np.array([
        arrhenius_k(T, A_true, Ea_true) * (1 + rng.normal(0, 0.05)) for T in temps_K
    ])
    T_field_K = 25.0 + 273.15
    point, lo, hi = bootstrap_time_to_threshold(
        temps_K, ks_noisy, T_field_K, threshold_frac=0.7, n_boot=500,
    )
    assert lo <= point <= hi
