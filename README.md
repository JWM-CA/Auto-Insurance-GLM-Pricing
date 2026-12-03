# Auto Insurance Frequency & Severity Pricing Engine

An interactive Streamlit app for the freMTPL2 French motor liability portfolio. Select a policy profile to estimate expected claims, average cost per claim, and pure premium in euros. The app scores the two fitted GLMs from their exported coefficients. Training data and fitted statsmodels objects stay outside the runtime.

## Run locally

Place `app.py`, `requirements.txt`, and the trusted `auto_glm_artifact.pkl` from your training run in the project root. Use Python 3.12 to match the deployment environment.

```bash
cd ~/Desktop/auto-insurance-pricing
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```

## Use the app

- **Policy pricing** shows annual frequency, claim severity, annual pure premium, and expected loss for the selected exposure. Expand the scoring calculation to inspect each log-scale contribution.
- **Portfolio validation** shows the exported holdout loss A/E, exposure-weighted normalized Gini, and driver age calibration. Changing a sidebar input changes the policy estimate. The validation tab always describes the saved test split.
- **Rating factors** shows frequency or severity relativities and the fitted coefficient table. A reference category has a multiplier of 1.0000. Numeric factors show the multiplier for a one-unit increase.

### Scoring

| Quantity | Calculation | Unit |
| --- | --- | --- |
| Annual frequency | exp(frequency linear predictor) | Claims per policy-year |
| Severity | exp(severity linear predictor) | EUR per claim |
| Annual pure premium | Annual frequency × severity | EUR per policy-year |
| Expected claims | Annual frequency × exposure | Claims per policy term |
| Expected loss | Annual pure premium × exposure | EUR per policy term |

Each linear predictor includes its intercept, the selected non-reference categorical coefficients, and the raw numeric values of `BonusMalus` and `VehPower` multiplied by their coefficients. The categorical references are driver age **36-50**, vehicle age **2-5yr**, area **C**, fuel **Regular**, and brand **B12**. The UI starts at bonus-malus 50, vehicle power 6, and exposure 1 year. The power control covers integer values 4 through 15. Pure premium covers modeled claim costs before expenses, commissions, taxes, and profit provisions.

The Poisson frequency model used log exposure as a training offset. The Gamma severity model used claim counts as variance weights on average policy severity. At scoring time, exposure is applied once to annual frequency or annual premium. A six-month policy therefore has half the annual expected losses with the same per-claim severity.

### Validation

Total loss A/E is aggregate observed loss divided by aggregate predicted loss. A value of 1.05 means observed losses exceeded the model estimate by 5%. Normalized Gini measures how well predicted annual pure premiums rank observed annual loss rates, using exposure weights and an observed-rate ranking as the perfect benchmark. The training benchmarks use observed claims per year of exposure and observed loss per claim.

## Deploy on Streamlit Community Cloud

1. Commit `app.py`, `requirements.txt`, `.gitignore`, `README.md`, and **the root `auto_glm_artifact.pkl`** to your GitHub repository. The ignore rules allow this artifact and exclude CSV and Parquet training data.
2. Select **Create app** in Community Cloud, then choose the repository, branch, and root entry point `app.py`.
3. In **Advanced settings**, select Python **3.12** and deploy.

After retraining, replace the root artifact with the new export and commit it. The app caches validated artifacts by file contents. Pickle deserialization executes trusted Python data, so deploy only artifacts produced by your own training pipeline. If the artifact is missing, incompatible, or has mismatched coefficient names, the app shows the loading error before scoring.

[Streamlit Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
