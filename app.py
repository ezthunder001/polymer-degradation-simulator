"""Polymer/Coating Degradation Timeline Simulator — interactive Streamlit
front-end for kinetics.py.

Fits Arrhenius parameters from accelerated-aging curves at multiple test
temperatures, extrapolates a service-life timeline at any field temperature,
and estimates time-to-threshold-failure with a bootstrap confidence band.
Generic method (ASTM D5870/G154-style accelerated weathering logic) — no
material identity implied by the bundled demo data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from kinetics import (
    fit_rate_constant, fit_arrhenius, extrapolate_timeline,
    time_to_threshold, bootstrap_time_to_threshold, R_GAS,
)

st.set_page_config(page_title="Polymer Degradation Timeline Simulator", page_icon="⏳", layout="wide")

st.title("⏳ Polymer / Coating Degradation Timeline Simulator")
st.caption(
    "Arrhenius time-temperature superposition: fit accelerated-aging data "
    "at multiple temperatures, extrapolate a real-world service-life "
    "timeline. Standard reliability-engineering method — bring your own "
    "degradation data (CSV) or use the bundled synthetic demo."
)

DATA_PATH = Path(__file__).parent / "sample_data" / "synthetic_aging_curves.csv"

uploaded = st.sidebar.file_uploader(
    "Upload degradation data (CSV: sample, temperature_C, time_h, property_value)",
    type="csv",
)
if uploaded is not None:
    df = pd.read_csv(uploaded)
    st.sidebar.success(f"Loaded {len(df)} rows from upload")
else:
    df = pd.read_csv(DATA_PATH)
    st.sidebar.info("Using bundled synthetic demo data (not real measurements)")

P0 = st.sidebar.number_input("P0 (property value at t=0)", value=100.0, min_value=0.01)
T_field_C = st.sidebar.slider("Field / service temperature (°C)", -10.0, 60.0, 25.0, 1.0)
threshold_pct = st.sidebar.slider("Failure threshold (% of P0 remaining)", 5, 95, 70, 5)

st.divider()
st.subheader("1. Per-temperature rate constants")

temps_C = sorted(df["temperature_C"].unique())
fig1 = go.Figure()
k_rows = []
for T_C in temps_C:
    g = df[df["temperature_C"] == T_C].sort_values("time_h")
    k, r2 = fit_rate_constant(g["time_h"].to_numpy(), g["property_value"].to_numpy(), P0=P0)
    k_rows.append({"temperature_C": T_C, "k_per_h": k, "r2": round(r2, 4)})
    y = np.log(g["property_value"].to_numpy() / P0)
    fig1.add_trace(go.Scatter(x=g["time_h"], y=y, mode="markers", name=f"{T_C:.0f}°C data"))
    t_line = np.linspace(g["time_h"].min(), g["time_h"].max(), 50)
    fig1.add_trace(go.Scatter(x=t_line, y=-k * t_line, mode="lines",
                               name=f"{T_C:.0f}°C fit (k={k:.2e}/h, R²={r2:.3f})"))
fig1.update_layout(xaxis_title="Time (h)", yaxis_title="ln(P / P0)", height=380, margin=dict(t=20))
st.plotly_chart(fig1, width="stretch")

k_df = pd.DataFrame(k_rows)
temps_K = k_df["temperature_C"].to_numpy() + 273.15
ks = k_df["k_per_h"].to_numpy()

st.divider()
st.subheader("2. Arrhenius fit")

fit = fit_arrhenius(temps_K, ks)
c1, c2, c3 = st.columns(3)
c1.metric("Activation energy Ea", f"{fit.Ea_J_per_mol/1000:.1f} kJ/mol")
c2.metric("Pre-exponential factor A", f"{fit.A:.2e} /h")
c3.metric("Arrhenius fit R²", f"{fit.r2:.4f}")

fig2 = go.Figure()
x = 1.0 / temps_K
y = np.log(ks)
fig2.add_trace(go.Scatter(x=x, y=y, mode="markers", name="fitted per-T k"))
x_line = np.linspace(x.min(), x.max(), 50)
y_line = np.log(fit.A) - fit.Ea_J_per_mol / R_GAS * x_line
fig2.add_trace(go.Scatter(x=x_line, y=y_line, mode="lines", name="Arrhenius fit"))
fig2.update_layout(xaxis_title="1/T (K⁻¹)", yaxis_title="ln(k)", height=350, margin=dict(t=20))
st.plotly_chart(fig2, width="stretch")

st.divider()
st.subheader("3. Extrapolated service-life timeline")

T_field_K = T_field_C + 273.15
t_max = st.slider("Timeline horizon (hours)", 100, 200_000, 20_000, 100)
t_arr = np.linspace(0, t_max, 300)
P_field = extrapolate_timeline(fit, T_field_K, t_arr, P0=P0)

threshold_frac = threshold_pct / 100.0
point, lo, hi = bootstrap_time_to_threshold(temps_K, ks, T_field_K, threshold_frac, n_boot=1000)

fig3 = go.Figure()
fig3.add_trace(go.Scatter(x=t_arr, y=P_field, mode="lines", name=f"P(t) at {T_field_C:.0f}°C"))
fig3.add_hline(y=P0 * threshold_frac, line_dash="dot", line_color="red",
               annotation_text=f"{threshold_pct}% threshold")
if np.isfinite(point):
    fig3.add_vline(x=point, line_dash="dot", line_color="gray")
fig3.update_layout(xaxis_title="Time (h)", yaxis_title="Property value", height=380, margin=dict(t=20))
st.plotly_chart(fig3, width="stretch")

c4, c5, c6 = st.columns(3)
c4.metric("Time to threshold", f"{point:,.0f} h" if np.isfinite(point) else "n/a")
c5.metric("95% CI low", f"{lo:,.0f} h" if np.isfinite(lo) else "n/a")
c6.metric("95% CI high", f"{hi:,.0f} h" if np.isfinite(hi) else "n/a")
st.caption(
    f"≈ {point/8760:,.1f} years at {T_field_C:.0f}°C service temperature "
    f"(bootstrap 95% CI: {lo/8760:,.1f}–{hi/8760:,.1f} years, n=1000 resamples "
    "of the Arrhenius-fit residuals)."
)

with st.expander("Recovery check against known ground truth (demo data only)"):
    st.markdown(
        """
The bundled synthetic dataset was generated from a **known** ground-truth
Ea=95.0 kJ/mol, A=3.50e10 /h (order-of-magnitude typical of polymer
thermal-oxidative degradation, not tied to any specific material) plus
noise. A correct fitting pipeline should recover values close to that
ground truth — this is checked exactly (noiseless case) in
`tests/test_kinetics.py`, and approximately here with the noisy demo data:
"""
    )
    st.write(f"Fitted Ea = **{fit.Ea_J_per_mol/1000:.1f} kJ/mol** (true: 95.0 kJ/mol)")
    st.write(f"Fitted A = **{fit.A:.2e} /h** (true: 3.50e10 /h)")

with st.expander("Model equations"):
    st.latex(r"P(t) = P_0 \, e^{-k(T)\,t}")
    st.latex(r"k(T) = A \, e^{-E_a / (RT)}")
    st.latex(r"\ln k = \ln A - \frac{E_a}{R}\cdot\frac{1}{T}")
    st.markdown(
        "Both fits are closed-form linear regressions (no nonlinear "
        "optimizer): per-temperature `k` from `ln(P/P0)` vs `t`, then "
        "`Ea`/`A` from `ln(k)` vs `1/T` across temperatures."
    )
