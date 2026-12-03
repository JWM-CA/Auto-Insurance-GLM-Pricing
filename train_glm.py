"""Train frequency and severity GLMs and export a compact pricing artifact."""

import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "cleaned_fremtpl2.parquet"
OUTPUT_FILE = PROJECT_DIR / "auto_glm_artifact.pkl"

AGE_BANDS = ["18-25", "26-35", "36-50", "51-65", "66+"]
FACTORS = {
    "DrivAge_Band": (AGE_BANDS, "36-50"),
    "VehAge_Band": (["0-1yr", "2-5yr", "6-10yr", "11+yr"], "2-5yr"),
    "Area": (list("ABCDEF"), "C"),
    "VehGas": (["Regular", "Diesel"], "Regular"),
    "VehBrand": (
        ["B1", "B2", "B3", "B4", "B5", "B6", "B10", "B11", "B12", "B13", "B14"],
        "B12",
    ),
}
NUMERIC = ["Exposure", "ClaimNb", "ClaimAmount", "AvgSeverity", "BonusMalus", "VehPower"]
PREDICTORS = " + ".join(
    [f"C({name}, Treatment(reference='{ref}'))" for name, (_, ref) in FACTORS.items()]
    + ["BonusMalus", "VehPower"]
)


def load_policies():
    df = pd.read_parquet(INPUT_FILE, columns=["IDpol", *NUMERIC, *FACTORS])
    if df.empty or df["IDpol"].isna().any() or not df["IDpol"].is_unique:
        raise ValueError("Expected a nonempty dataset with one row per policy ID.")

    for name in NUMERIC:
        df[name] = pd.to_numeric(df[name], errors="raise").astype("float64")
        if not np.isfinite(df[name]).all():
            raise ValueError(f"{name} contains missing or nonfinite values.")

    for name, (levels, _) in FACTORS.items():
        if not df[name].isin(levels).all():
            raise ValueError(f"{name} contains a missing or unexpected rating level.")
        df[name] = pd.Categorical(df[name], categories=levels)

    counts = df["ClaimNb"]
    if not ((df["Exposure"] > 0) & (df["Exposure"] <= 1)).all():
        raise ValueError("Exposure must be in (0, 1].")
    if not (counts.between(0, 4) & counts.eq(np.floor(counts))).all():
        raise ValueError("ClaimNb must be an integer from 0 to 4.")

    positive = counts > 0
    if (df.loc[positive, ["AvgSeverity", "ClaimAmount"]] <= 0).any().any():
        raise ValueError("Gamma severity requires positive losses for each claiming policy.")
    if (df.loc[~positive, ["AvgSeverity", "ClaimAmount"]] != 0).any().any():
        raise ValueError("A zero-claim policy has a nonzero loss or severity.")
    if not np.allclose(df["AvgSeverity"] * counts, df["ClaimAmount"], rtol=1e-7, atol=1e-6):
        raise ValueError("AvgSeverity times ClaimNb does not reconcile to ClaimAmount.")
    return df


def check_fit(result, name):
    if not result.converged:
        raise RuntimeError(f"{name} GLM did not converge.")
    if result.df_model + 1 < len(result.params):
        raise ValueError(f"{name} design is rank deficient. Check training factor coverage.")
    if not np.isfinite([result.params, result.bse, result.pvalues]).all():
        raise ValueError(f"{name} has nonfinite estimates or inference statistics.")


def relativities(result):
    return pd.DataFrame({
        "Term": result.params.index.to_list(),
        "Coef": result.params.to_numpy(),
        "Std_Err": result.bse.to_numpy(),
        "P_Value": result.pvalues.to_numpy(),
        "Relativity": np.exp(result.params.to_numpy()),
    })


def normalized_gini(test_df):
    """Evaluate the ranking of annual loss rates, using exposure as the weight."""
    exposure = test_df["Exposure"]
    loss = test_df["ClaimAmount"]
    if loss.sum() == 0:
        raise ValueError("Test losses sum to zero. Normalized Gini is undefined.")

    def concentration_gini(score):
        # Pool tied scores so their ordering cannot change the result.
        grouped = pd.DataFrame({"score": score, "exposure": exposure, "loss": loss})
        grouped = grouped.groupby("score", sort=True)[["exposure", "loss"]].sum()
        widths = grouped["exposure"].to_numpy() / exposure.sum()
        heights = np.r_[0.0, grouped["loss"].cumsum().to_numpy() / loss.sum()]
        return 1.0 - np.dot(widths, heights[:-1] + heights[1:])

    perfect_gini = concentration_gini(loss / exposure)
    if perfect_gini <= np.finfo(float).eps:
        raise ValueError("Test loss rates have no measurable dispersion. Gini is undefined.")
    return float(concentration_gini(test_df["Pred_Pure_Premium_Rate"]) / perfect_gini)


def export_artifact(artifact):
    payload = pickle.dumps(artifact, protocol=pickle.HIGHEST_PROTOCOL)
    if len(payload) >= 1_000_000:
        raise ValueError(f"Artifact exceeds the size limit at {len(payload):,} bytes.")

    # Publish only a complete file, even when replacing an earlier fit.
    with tempfile.NamedTemporaryFile(dir=OUTPUT_FILE.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        temp_path.write_bytes(payload)
        os.replace(temp_path, OUTPUT_FILE)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Saved {OUTPUT_FILE.name} ({len(payload):,} bytes).")


def main():
    df = load_policies()
    np.random.seed(42)
    train_df, test_df = train_test_split(df, test_size=0.20, random_state=42)
    del df
    train_sev = train_df.loc[train_df["ClaimNb"] > 0]
    if train_sev.empty:
        raise ValueError("The training split contains no claiming policies.")
    print(f"Training policies: {len(train_df):,} | Test policies: {len(test_df):,}")

    freq_model = smf.glm(
        formula=f"ClaimNb ~ {PREDICTORS}",
        data=train_df,
        family=sm.families.Poisson(link=sm.families.links.Log()),
        offset=np.log(train_df["Exposure"]),
        missing="raise",
    ).fit()
    check_fit(freq_model, "Frequency")
    print("\nFrequency model")
    print(freq_model.summary())
    test_df["Pred_Claims"] = freq_model.predict(test_df, offset=np.log(test_df["Exposure"]))
    freq_params = freq_model.params.to_dict()
    freq_relativities = relativities(freq_model)
    del freq_model

    sev_model = smf.glm(
        formula=f"AvgSeverity ~ {PREDICTORS}",
        data=train_sev,
        family=sm.families.Gamma(link=sm.families.links.Log()),
        var_weights=train_sev["ClaimNb"],
        missing="raise",
    ).fit()
    check_fit(sev_model, "Severity")
    print("\nSeverity model")
    print(sev_model.summary())
    test_df["Pred_Sev"] = sev_model.predict(test_df)
    test_df["Pred_Loss"] = test_df["Pred_Claims"] * test_df["Pred_Sev"]
    test_df["Pred_Pure_Premium_Rate"] = test_df["Pred_Loss"] / test_df["Exposure"]
    scored = test_df[["Pred_Claims", "Pred_Sev", "Pred_Loss", "Pred_Pure_Premium_Rate"]]
    if not (np.isfinite(scored) & (scored > 0)).all().all():
        raise ValueError("Test predictions must be finite and positive.")

    total_ae = float(test_df["ClaimAmount"].sum() / test_df["Pred_Loss"].sum())
    gini = normalized_gini(test_df)
    ae_by_age = test_df.groupby("DrivAge_Band", observed=False).agg(
        Exposure=("Exposure", "sum"),
        Actual_Claims=("ClaimNb", "sum"),
        Pred_Claims=("Pred_Claims", "sum"),
        Actual_Loss=("ClaimAmount", "sum"),
        Pred_Loss=("Pred_Loss", "sum"),
    ).reset_index()
    ae_by_age["Freq_AE"] = ae_by_age["Actual_Claims"] / ae_by_age["Pred_Claims"].replace(0, np.nan)
    ae_by_age["Loss_AE"] = ae_by_age["Actual_Loss"] / ae_by_age["Pred_Loss"].replace(0, np.nan)
    print(f"\nOut-of-sample total loss A/E: {total_ae:.4f}")
    print(f"Out-of-sample exposure-weighted normalized Gini: {gini:.4f}")
    print("\nOut-of-sample A/E by driver age")
    print(ae_by_age.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))

    # Portfolio base metrics are observed training averages.
    train_claims = train_df["ClaimNb"].sum()
    metrics = {
        "train_size": len(train_df),
        "test_size": len(test_df),
        "total_ae": total_ae,
        "normalized_gini": gini,
        "portfolio_base_freq": float(train_claims / train_df["Exposure"].sum()),
        "portfolio_base_sev": float(train_df["ClaimAmount"].sum() / train_claims),
    }
    export_artifact({
        "freq_params": freq_params,
        "sev_params": sev_model.params.to_dict(),
        "freq_relativities": freq_relativities,
        "sev_relativities": relativities(sev_model),
        "ae_by_age": ae_by_age,
        "metrics": metrics,
    })


if __name__ == "__main__":
    main()
