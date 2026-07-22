"""Generate synthetic accelerated-aging degradation curves at multiple test
temperatures, built from a KNOWN Arrhenius ground truth (Ea, A) plus noise.

Not real measurements — used only to exercise the fitting pipeline and to
demonstrate that it recovers the known ground truth (the same "flat R=100%"
honesty pattern used in spectra-parser / atmospheric-cooling-solver). Sample
labels are generic (Test_T1/T2/T3), no material identity implied.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from kinetics import arrhenius_k

OUT = Path(__file__).parent / "sample_data" / "synthetic_aging_curves.csv"

# Ground truth — a generic mid-range Ea typical of polymer thermal-oxidative
# degradation (order of magnitude only; not tied to any specific material).
TRUE_EA = 95_000.0     # J/mol
TRUE_A = 3.5e10        # 1/hour
TEST_TEMPS_C = [70.0, 85.0, 100.0]   # accelerated aging chamber temperatures
DURATION_H = 500.0
N_POINTS = 12
P0 = 100.0             # arbitrary property units (e.g. "% of initial value")


def main() -> None:
    rng = np.random.default_rng(11)
    rows = []
    for T_C in TEST_TEMPS_C:
        T_K = T_C + 273.15
        k = arrhenius_k(T_K, TRUE_A, TRUE_EA)
        t = np.linspace(0, DURATION_H, N_POINTS)
        P_true = P0 * np.exp(-k * t)
        noise = rng.normal(0, 0.015 * P0, size=t.size)
        P_noisy = np.clip(P_true + noise, 0.1, None)
        for ti, pi in zip(t, P_noisy):
            rows.append({
                "sample": f"Test_{T_C:.0f}C",
                "temperature_C": T_C,
                "time_h": round(float(ti), 1),
                "property_value": round(float(pi), 3),
            })

    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df)} rows -> {OUT}")
    print(f"Ground truth: Ea={TRUE_EA/1000:.1f} kJ/mol, A={TRUE_A:.2e} 1/h")


if __name__ == "__main__":
    main()
