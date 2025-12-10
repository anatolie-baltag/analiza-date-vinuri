import pandas as pd

# ==========================
# 0. SETĂRI DE BAZĂ
# ==========================

INPUT_FILE = "preprocessing_with_value_ratio.csv"
OUTPUT_STATS_FILE = "descriptive_stats.csv"
OUTPUT_CATEGORICAL_FILE = "categorical_distributions.csv"


# ==========================
# 1. ÎNCĂRCARE SET DE DATE
# ==========================

df = pd.read_csv(INPUT_FILE, encoding="utf-8")
print("Fișier încărcat:", INPUT_FILE)
print("Dimensiune:", df.shape)


# ==========================
# 2. STATISTICI DESCRIPTIVE
#    pentru: price, points, alcohol
# ==========================

numeric_cols = ["price", "points", "alcohol"]

# Conversie la numeric (dacă există valori textuale)
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    else:
        print(f"Avertisment: coloana numerică '{col}' nu există în fișier!")

# Calculul statisticilor descriptive
stats = df[numeric_cols].agg(["mean", "median", "std"])

# Salvare în fișier CSV
stats.to_csv(OUTPUT_STATS_FILE, encoding="utf-8-sig")
print(f"\nStatistici descriptive salvate în: {OUTPUT_STATS_FILE}")
print(stats)


# ==========================
# 3. DISTRIBUȚIA VARIABILELOR CATEGORICE
#    pentru: country, province, category, variety, vintage
# ==========================

categorical_cols = ["country", "province", "category", "variety", "vintage"]

dist_list = []

for col in categorical_cols:
    if col not in df.columns:
        print(f"Avertisment: coloana '{col}' nu există în fișier, e sărită.")
        continue

    counts = df[col].value_counts(dropna=False).reset_index()
    counts.columns = ["value", "count"]
    counts["variable"] = col

    # reordonăm coloanele pentru claritate
    counts = counts[["variable", "value", "count"]]
    dist_list.append(counts)

if dist_list:
    dist_df = pd.concat(dist_list, ignore_index=True)
else:
    dist_df = pd.DataFrame(columns=["variable", "value", "count"])

# Salvare distribuții în fișier CSV
dist_df.to_csv(OUTPUT_CATEGORICAL_FILE, index=False, encoding="utf-8-sig")
print(f"\nDistribuțiile variabilelor categorice au fost salvate în: {OUTPUT_CATEGORICAL_FILE}")

# Previzualizare rezultate
print("\nPrevizualizare distribuții categorice:")
print(dist_df.head(20))
