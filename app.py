"""Interactive two-part GLM pricing for the freMTPL2 motor portfolio."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


ARTIFACT = Path(__file__).resolve().with_name("auto_glm_artifact.pkl")
FACTORS = {
    "DrivAge_Band": ("Driver Age", "36-50", ["18-25", "26-35", "36-50", "51-65", "66+"]),
    "VehAge_Band": ("Vehicle Age", "2-5yr", ["0-1yr", "2-5yr", "6-10yr", "11+yr"]),
    "Area": ("Territory Rating", "C", list("ABCDEF")),
    "VehGas": ("Fuel Type", "Regular", ["Regular", "Diesel"]),
    "VehBrand": ("Vehicle Brand", "B12", [
        "B1", "B2", "B3", "B4", "B5", "B6", "B10", "B11", "B12", "B13", "B14",
    ]),
}
AREA_LABELS = {
    "A": "A - Rural (Lowest Density)",
    "B": "B - Semi-Rural",
    "C": "C - Suburban (Baseline)",
    "D": "D - Urban",
    "E": "E - High-Density Urban",
    "F": "F - Dense Metro (Highest Density)",
}
CURRENCIES = {
    "EUR (€)": ("€", 1.0, "EUR"),
    "CAD ($)": ("CAD $", 1.50, "CAD"),
}
NUMERIC = {"BonusMalus": ("Bonus-Malus", 50), "VehPower": ("Vehicle Power", 6)}


def term(field, ref, level):
    return f"C({field}, Treatment(reference='{ref}'))[T.{level}]"


@st.cache_resource(show_spinner=False)
def load_artifact(payload):
    data = pickle.loads(payload)
    bands = FACTORS["DrivAge_Band"][2]
    age = data["ae_by_age"].copy()
    age["DrivAge_Band"] = pd.Categorical(age["DrivAge_Band"], categories=bands, ordered=True)
    data["ae_by_age"] = age.sort_values("DrivAge_Band").reset_index(drop=True)
    return data


def controls():
    with st.sidebar:
        currency_label = st.radio("Currency", list(CURRENCIES.keys()), horizontal=True)
        currency = CURRENCIES[currency_label]
        st.divider()

        st.subheader("Risk Profile")
        profile = {}
        for field, (label, ref, levels) in FACTORS.items():
            if field == "Area":
                profile[field] = st.selectbox(
                    label, levels, index=levels.index(ref),
                    format_func=lambda code: AREA_LABELS[code],
                )
            else:
                profile[field] = st.selectbox(label, levels, index=levels.index(ref))
        profile["BonusMalus"] = st.slider("Bonus-Malus Score", 50, 150, 50)
        profile["VehPower"] = st.slider("Vehicle Power", 4, 15, 6)

        st.divider()
        exposure = st.number_input("Exposure (Years)", 0.10, 1.00, 1.00, 0.05, format="%.2f")
        loading = st.slider("Expense & Profit Loading", 0, 40, 25, format="%d%%")

        st.divider()
        st.caption("Built by **Joowon Moon**\n\nB.A. Statistics & Economics, McGill University")
    return profile, exposure, loading / 100, currency


def score(data, profile):
    params = [data["freq_params"], data["sev_params"]]
    eta = np.array([p["Intercept"] for p in params], dtype=float)
    rows = []
    for field, (label, ref, _) in FACTORS.items():
        value = profile[field]
        effect = np.array([0.0 if value == ref else p[term(field, ref, value)] for p in params])
        eta += effect
        display_val = AREA_LABELS[value] if field == "Area" else str(value)
        rows.append((label, display_val, *np.exp(effect)))
    for field, (label, baseline) in NUMERIC.items():
        value = profile[field]
        beta = np.array([p[field] for p in params])
        eta += beta * value
        rows.append((label, str(value), *np.exp(beta * (value - baseline))))
    table = pd.DataFrame(rows, columns=["Factor", "Selection", "Freq_Rel", "Sev_Rel"])
    table["Combined_Rel"] = table["Freq_Rel"] * table["Sev_Rel"]
    return eta, table


def rating_chart(table):
    colors = ["#BD6B29" if v > 1.001 else "#116C72" if v < 0.999 else "#77858C" for v in table["Combined_Rel"]]
    fig = go.Figure(go.Bar(
        x=table["Combined_Rel"],
        y=table["Factor"],
        orientation="h",
        marker_color=colors,
        text=[f"{v:.2f}×" for v in table["Combined_Rel"]],
        textposition="outside",
        customdata=table["Selection"],
        hovertemplate="%{y} (%{customdata})<br>Multiplier: %{x:.4f}×<extra></extra>",
    ))
    fig.add_vline(x=1.0, line_dash="dash", line_color="#555")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="Pure Premium Multiplier vs. Baseline (1.00×)", range=[0, max(1.5, table["Combined_Rel"].max() * 1.2)])
    fig.update_layout(height=340, margin=dict(l=0, r=20, t=10, b=35))
    return fig


def main():
    st.set_page_config(page_title="Auto Insurance Pricing Engine | Joowon Moon", layout="wide")
    st.title("Auto Insurance Pricing Engine")
    st.caption("Two-Part Poisson-Gamma GLM · freMTPL2 Portfolio · Developed by Joowon Moon (McGill University)")

    try:
        data = load_artifact(ARTIFACT.read_bytes())
    except Exception as exc:
        st.error(f"Could not load auto_glm_artifact.pkl: {exc}")
        st.stop()

    profile, exposure, loading, (symbol, fx, code) = controls()
    eta, table = score(data, profile)
    freq, sev_eur = np.exp(eta)
    pure = exposure * freq * sev_eur * fx
    gross = pure / (1 - loading)

    tab1, tab2 = st.tabs(["Pricing Calculator", "Model Validation (A/E & Gini)"])

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Annual Frequency", f"{freq:.2%}")
        c2.metric("Expected Severity", f"{symbol}{sev_eur * fx:,.2f}")
        c3.metric("Pure Premium", f"{symbol}{pure:,.2f}")
        c4.metric("Gross Premium", f"{symbol}{gross:,.2f}")
        if code == "CAD":
            st.caption("Converted from EUR at a fixed 1.50 CAD/EUR rate.")

        st.subheader("Risk Factor Impact (Relativities)")
        st.plotly_chart(rating_chart(table), use_container_width=True)

        with st.expander("View Detailed Relativity Table & Formula"):
            st.dataframe(
                table.rename(columns={
                    "Freq_Rel": "Freq Multiplier",
                    "Sev_Rel": "Sev Multiplier",
                    "Combined_Rel": "Pure Premium Multiplier",
                }),
                hide_index=True,
                use_container_width=True,
            )
            st.latex(
                rf"\lambda = e^{{{eta[0]:.4f}}} = {freq:.4%}, \quad "
                rf"\mu = e^{{{eta[1]:.4f}}} = €{sev_eur:,.2f}, \quad "
                rf"P_{{\text{{gross}}}} = \frac{{{exposure:.2f} \times \lambda \times \mu}}{{1 - {loading:.2f}}}"
            )

    with tab2:
        m = data["metrics"]
        age = data["ae_by_age"]
        k1, k2, k3 = st.columns(3)
        k1.metric("Out-of-Sample Loss A/E", f"{m['total_ae']:.4f}")
        k2.metric("Normalized Gini", f"{m['normalized_gini']:.4f}")
        k3.metric("Test Policies", f"{m['test_size']:,}")

        fig = make_subplots(specs=[[{"secondary_y": True}]])
        x = age["DrivAge_Band"].astype(str)
        fig.add_trace(go.Bar(x=x, y=age["Actual_Claims"], name="Actual Claims", marker_color="#68A6A9"), secondary_y=False)
        fig.add_trace(go.Bar(x=x, y=age["Pred_Claims"], name="Expected Claims", marker_color="#B6CDD1"), secondary_y=False)
        fig.add_trace(go.Scatter(x=x, y=age["Freq_AE"], name="Frequency A/E", mode="lines+markers", line=dict(color="#435BA3")), secondary_y=True)
        fig.add_trace(go.Scatter(x=x, y=age["Loss_AE"], name="Loss A/E", mode="lines+markers", line=dict(color="#BD6B29")), secondary_y=True)
        fig.add_hline(y=1.0, line_dash="dash", line_color="#555", secondary_y=True)
        fig.update_layout(barmode="group", height=360, margin=dict(l=0, r=0, t=30, b=20), legend=dict(orientation="h", y=1.15))
        fig.update_yaxes(title_text="Claim Count", secondary_y=False)
        fig.update_yaxes(title_text="A/E Ratio", range=[0, 1.4], showgrid=False, secondary_y=True)
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("View GLM Coefficients"):
            st.write("**Frequency (Poisson GLM)**")
            st.dataframe(data["freq_relativities"], hide_index=True, use_container_width=True)
            st.write("**Severity (Gamma GLM)**")
            st.dataframe(data["sev_relativities"], hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
