import pandas as pd
import numpy as np

# ========== ÎNCĂRCARE FIȘIER ==========
df = pd.read_csv("preprocessing_with_value_ratio.csv", encoding="utf-8")

# Conversii numerice
for col in ["price", "points", "alcohol"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# ======================================================
# 1. CORELATII NUMERICE (PEARSON)
# ======================================================

corr_price_points = df["price"].corr(df["points"])
corr_alcohol_points = df["alcohol"].corr(df["points"])

# ======================================================
# 2. ETA-SQUARED PENTRU VARIABILE CATEGORICE vs NUMERICE
# ======================================================

def eta_squared(df, cat_col, num_col):
    """
    Calculează eta squared (η²) = varianța explicată de variabile categorice.
    """
    groups = df.groupby(cat_col)[num_col]
    overall_mean = df[num_col].mean()

    ss_between = sum(g.size * (g.mean() - overall_mean)**2 for name, g in groups)
    ss_total = sum((df[num_col] - overall_mean)**2)

    if ss_total == 0:
        return np.nan
    return ss_between / ss_total


eta_province_price = eta_squared(df, "province", "price")
eta_province_points = eta_squared(df, "province", "points")

eta_variety_price = eta_squared(df, "variety", "price")
eta_variety_points = eta_squared(df, "variety", "points")

# ======================================================
# 3. SALVĂM TOATE CORELATIILE ÎNTR-UN CSV
# ======================================================

results = pd.DataFrame([
    ["price vs points (pearson)", corr_price_points],
    ["alcohol vs points (pearson)", corr_alcohol_points],
    ["province vs price (eta²)", eta_province_price],
    ["province vs points (eta²)", eta_province_points],
    ["variety vs price (eta²)", eta_variety_price],
    ["variety vs points (eta²)", eta_variety_points]
], columns=["relationship", "correlation_value"])

results.to_csv("correlation_results.csv", index=False, encoding="utf-8-sig")

print("Rezultatele corelațiilor au fost salvate în correlation_results.csv\n")
print(results)
