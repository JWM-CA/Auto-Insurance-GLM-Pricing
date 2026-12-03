import pandas as pd
import numpy as np

print("1. Loading raw datasets...")
freq = pd.read_csv("freMTPL2freq.csv")
sev = pd.read_csv("freMTPL2sev.csv")

# 1) Clean Exposure and cap extreme claim counts (standard actuarial preprocessing)
freq = freq[freq["Exposure"] > 0].copy()
freq["Exposure"] = freq["Exposure"].clip(upper=1.0)
freq["ClaimNb"] = freq["ClaimNb"].clip(upper=4)

# 2) Aggregate severity at policy level (IDpol)
sev_agg = sev.groupby("IDpol", as_index=False)["ClaimAmount"].sum()

# 3) Merge frequency and severity tables
df = pd.merge(freq, sev_agg, on="IDpol", how="left")
df["ClaimAmount"] = df["ClaimAmount"].fillna(0.0)

# 4) Remove inconsistent records between claim count and claim amount
inconsistent = ((df["ClaimNb"] > 0) & (df["ClaimAmount"] <= 0)) | (
    (df["ClaimNb"] == 0) & (df["ClaimAmount"] > 0)
)
print(f"Removed inconsistent records: {inconsistent.sum():,}")
df = df[~inconsistent].copy()

# 5) Create actuarial rating bands (binning)
df["DrivAge_Band"] = pd.cut(
    df["DrivAge"],
    bins=[17, 25, 35, 50, 65, 100],
    labels=["18-25", "26-35", "36-50", "51-65", "66+"],
)
df["VehAge_Band"] = pd.cut(
    df["VehAge"],
    bins=[-1, 1, 5, 10, 100],
    labels=["0-1yr", "2-5yr", "6-10yr", "11+yr"],
)

# 6) Calculate average severity per claim for positive claim records
df["AvgSeverity"] = np.where(df["ClaimNb"] > 0, df["ClaimAmount"] / df["ClaimNb"], 0.0)

df.to_parquet("cleaned_fremtpl2.parquet", index=False)

print("\nPreprocessing complete! Portfolio summary:")
print(f"- Total valid policies: {len(df):,}")
print(f"- Policies with claims: {(df['ClaimNb'] > 0).sum():,}")
print(f"- Annualized claim frequency: {df['ClaimNb'].sum() / df['Exposure'].sum():.4f}")
print(
    f"- Average claim severity: {df.loc[df['ClaimNb'] > 0, 'ClaimAmount'].sum() / df['ClaimNb'].sum():,.2f} EUR"
)
