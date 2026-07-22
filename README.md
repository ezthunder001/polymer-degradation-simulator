# Polymer / Coating Degradation Timeline Simulator

Arrhenius time-temperature superposition: fit accelerated-aging degradation
curves measured at several elevated temperatures, extrapolate a real-world
service-life timeline at any field temperature, estimate time-to-threshold
failure with a bootstrap confidence band.

![Python](https://img.shields.io/badge/python-3.11+-blue) ![Streamlit](https://img.shields.io/badge/streamlit-1.38+-red)

## Why this exists

Real-time aging tests take years. Accelerated aging (elevated temperature,
UV exposure, etc.) compresses that into weeks — but converting an
accelerated-test result into a real-world service-life estimate requires a
kinetic model, not a straight-line guess. Arrhenius time-temperature
superposition is the standard method (the logic behind ASTM D5870 / G154
accelerated-weathering programs): measure the degradation rate at 2+
elevated temperatures, fit an activation energy, then extrapolate the rate
down to the field-use temperature.

Generic tool — no material identity implied by the bundled demo data (see
below), works for any polymer/coating property that degrades
approximately first-order in time (mass loss, adhesion strength, a
spectroscopic peak ratio, etc.).

## Model

```
P(t) = P0 * exp(-k(T) * t)              first-order property decay
k(T) = A * exp(-Ea / (R*T))             Arrhenius rate constant
ln k = ln A - (Ea/R) * (1/T)            linearized — fit by linear regression
```

Both fits are closed-form linear regressions (`numpy.polyfit`), no
nonlinear optimizer:
1. Per temperature: `ln(P/P0)` vs `t` → slope gives `k`
2. Across temperatures: `ln(k)` vs `1/T` → slope gives `Ea`, intercept gives `A`

Confidence bands on time-to-threshold come from bootstrap resampling of the
Arrhenius-fit residuals (1000 resamples), not a hand-wavy error bar.

## Data

**Synthetic only** (`generate_synthetic_data.py`) — accelerated-aging
curves at 3 test temperatures (70/85/100°C), generated from a **known**
ground-truth Ea=95.0 kJ/mol, A=3.50e10 /h (an order-of-magnitude typical
value for polymer thermal-oxidative degradation, not tied to any specific
material or dataset) plus 1.5% noise. Generic sample names
(`Test_70C`/`Test_85C`/`Test_100C`).

No public multi-temperature reference dataset as clean as
[spectra-parser](https://github.com/ezthunder001/spectra-parser)'s NIST
WebBook spectra or
[atmospheric-cooling-solver](https://github.com/ezthunder001/atmospheric-cooling-solver)'s
ASTM G173 reference was readily available for this one — synthetic data
with a known ground truth is the honest choice here rather than a stretch
citation.

## Validation — recovering a known ground truth

The core check (`tests/test_kinetics.py`): generate **noiseless**
multi-temperature data from a known `(Ea, A)`, fit it back, and require
near-exact recovery (relative error < 1e-6 for Ea). This is an analytic
identity, not a fitted result — the same "flat R=100%" honesty pattern used
across this portfolio's other tools. The app also shows fitted-vs-true `Ea`
and `A` on the (noisy) bundled demo data live.

## Run it

```bash
pip install -r requirements.txt
python generate_synthetic_data.py   # writes sample_data/synthetic_aging_curves.csv
pytest tests/                       # 6 tests: identities, monotonicity, bootstrap CI sanity
streamlit run app.py
```

Bring your own data via the sidebar file uploader: CSV with columns
`sample, temperature_C, time_h, property_value`.

## Project structure

```
polymer_degradation_simulator/
├── kinetics.py                     # Arrhenius fitting, extrapolation, bootstrap CI
├── generate_synthetic_data.py      # builds the synthetic demo curves
├── app.py                          # Streamlit UI — fits, plots, timeline, recovery check
├── tests/test_kinetics.py          # analytic ground-truth recovery + sanity checks
└── sample_data/synthetic_aging_curves.csv
```
