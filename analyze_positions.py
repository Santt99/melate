import pandas as pd
import numpy as np

# Load data
df = pd.read_csv("Melate.csv")
df.columns = [c.strip().upper() for c in df.columns]
df["FECHA"] = pd.to_datetime(df["FECHA"], format="%d/%m/%Y", errors="coerce")

# Filter modern era (numbers 1-56)
MAIN_COLS = ["R1", "R2", "R3", "R4", "R5", "R6"]
for c in MAIN_COLS:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# Filter to modern draws (after 2015 and all numbers <= 56)
modern = df[df["FECHA"] >= "2015-01-01"].copy()
modern = modern[(modern[MAIN_COLS] <= 56).all(axis=1)]

print(f"Total modern draws analyzed: {len(modern)}\n")

# Analyze each position
print("=" * 70)
print("DISTRIBUTION ANALYSIS BY POSITION")
print("=" * 70)

for col in MAIN_COLS:
    values = modern[col].dropna()
    print(f"\n{col}:")
    print(f"  Min: {values.min():.0f}")
    print(f"  Max: {values.max():.0f}")
    print(f"  Mean: {values.mean():.2f}")
    print(f"  Median: {values.median():.2f}")
    print(f"  Std Dev: {values.std():.2f}")
    
    # Percentiles
    p25, p75 = values.quantile([0.25, 0.75])
    print(f"  25th percentile: {p25:.0f}")
    print(f"  75th percentile: {p75:.0f}")
    print(f"  Range where 50% of values fall: [{p25:.0f} - {p75:.0f}]")

print("\n" + "=" * 70)
print("QUARTILE RANGES (where each position typically falls)")
print("=" * 70)

for col in MAIN_COLS:
    values = modern[col].dropna()
    q10, q25, q50, q75, q90 = values.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
    print(f"\n{col}:")
    print(f"  90% of values: [{q10:.0f} - {q90:.0f}]")
    print(f"  50% of values: [{q25:.0f} - {q75:.0f}]")
    print(f"  Median: {q50:.0f}")
