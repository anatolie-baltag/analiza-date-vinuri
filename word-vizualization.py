import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ======================================================
# SETĂRI GENERALE
# ======================================================

plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["xtick.labelsize"] = 9
plt.rcParams["ytick.labelsize"] = 9

sns.set(style="whitegrid")


# ======================================================
# 1. BARPLOT – CORELAREA TOP 50 CUVINTE CU PREȚUL ȘI RATINGUL
#    (word_price_points_correlation_top50.csv)
# ======================================================

def plot_word_price_points_barplot(
    input_file="word_price_points_correlation_top50.csv",
    output_file="barplot_word_price_points_correlation.png"
):
    """
    Creează un barplot pentru corelația fiecărui cuvânt cu price și points.
    """
    df = pd.read_csv(input_file, encoding="utf-8")

    # Sortăm cuvintele după numărul de documente (optional: după doc_count)
    if "doc_count" in df.columns:
        df = df.sort_values("doc_count", ascending=False)
    else:
        df = df.copy()

    words = df["word"].astype(str).tolist()
    x = np.arange(len(words))

    corr_price = df["corr_with_price"].values
    corr_points = df["corr_with_points"].values

    width = 0.4

    fig, ax = plt.subplots(figsize=(16, 7))

    ax.bar(x - width/2, corr_price, width, label="Corelație cu prețul", alpha=0.8)
    ax.bar(x + width/2, corr_points, width, label="Corelație cu punctajul", alpha=0.8)

    ax.set_title("Corelația celor mai frecvente 50 de cuvinte cu prețul și ratingul")
    ax.set_xlabel("Cuvânt")
    ax.set_ylabel("Coeficient de corelație (Pearson)")
    ax.set_xticks(x)
    ax.set_xticklabels(words, rotation=60, ha="right")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"[OK] Barplot cu corelațiile cuvintelor salvat ca: {output_file}")


# ======================================================
# 2. HEATMAP – CORELAȚIA TOP 50 CUVINTE CU VARIETĂȚILE (VARIETY)
#    (word_variety_association_top50.csv)
# ======================================================

def plot_word_variety_heatmap(
    input_file="word_variety_association_top50.csv",
    output_file="heatmap_word_variety.png",
    top_varieties=15
):
    """
    Creează un heatmap (cuvinte × soiuri) bazat pe share_in_variety.
    Pentru lizibilitate, se limitează la top N soiuri după numărul de vinuri.
    """
    df = pd.read_csv(input_file, encoding="utf-8")

    # Dacă există info despre docs_in_variety, o folosim pentru a selecta soiurile cu acoperire mare
    if "docs_in_variety" in df.columns:
        variety_order = (
            df.groupby("variety")["docs_in_variety"]
            .max()
            .sort_values(ascending=False)
            .head(top_varieties)
            .index.tolist()
        )
        df = df[df["variety"].isin(variety_order)]
    else:
        # dacă nu există, luăm top_varieties după numărul de rânduri
        variety_counts = df["variety"].value_counts().head(top_varieties).index
        df = df[df["variety"].isin(variety_counts)]
        variety_order = variety_counts.tolist()

    # Pivot: rânduri = cuvinte, coloane = variety, valori = share_in_variety
    heat_df = df.pivot_table(
        index="word",
        columns="variety",
        values="share_in_variety",
        aggfunc="mean"  # dacă sunt mai multe rânduri pentru același (word, variety)
    )

    # Reordonăm coloanele (varietățile) după ordine stabilită mai sus
    heat_df = heat_df[variety_order]

    # Înlocuim NaN cu 0 (înseamnă că acel cuvânt nu apare în acel soi)
    heat_df = heat_df.fillna(0)

    plt.figure(figsize=(16, 10))
    sns.heatmap(
        heat_df,
        cmap="viridis",
        linewidths=0.5,
        linecolor="lightgray"
    )

    plt.title("Asocierea celor 50 de cuvinte cele mai frecvente cu soiurile de vin (variety)")
    plt.xlabel("Variety")
    plt.ylabel("Cuvânt")
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"[OK] Heatmap cu asocierea cuvintelor cu soiurile salvat ca: {output_file}")


# ======================================================
# 3. HEATMAP – CORELATII NUMERICE
#    (folosim preprocessing_with_value_ratio.csv ca în corelatii.py)
# ======================================================

def plot_numeric_correlation_heatmap(
    input_file="preprocessing_with_value_ratio.csv",
    output_file="heatmap_numeric_correlations.png"
):
    """
    Creează un heatmap pentru corelațiile numerice dintre price, points, alcohol
    și price_quality_ratio.
    """
    df = pd.read_csv(input_file, encoding="utf-8")

    numeric_cols = ["price", "points", "alcohol", "price_quality_ratio"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    corr_mat = df[numeric_cols].corr(method="pearson")

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        corr_mat,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True
    )
    plt.title("Matricea corelațiilor numerice (price, points, alcohol, price_quality_ratio)")
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"[OK] Heatmap corelații numerice salvat ca: {output_file}")


# ======================================================
# 4. SCATTER PLOTS PENTRU RELAȚII INDIVIDUALE
#    (price vs points, alcohol vs points)
# ======================================================

def plot_scatter_relationships(
    input_file="preprocessing_with_value_ratio.csv",
    output_file="scatter_relationships.png"
):
    """
    Creează scatter plots pentru relațiile numerice:
    - price vs points
    - alcohol vs points
    """
    df = pd.read_csv(input_file, encoding="utf-8")

    for col in ["price", "points", "alcohol"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Scatter: price vs points
    axes[0].scatter(df["price"], df["points"], alpha=0.4)
    axes[0].set_title("Relația dintre preț și punctaj")
    axes[0].set_xlabel("Preț (price)")
    axes[0].set_ylabel("Punctaj (points)")

    # Scatter: alcohol vs points
    axes[1].scatter(df["alcohol"], df["points"], alpha=0.4)
    axes[1].set_title("Relația dintre alcool și punctaj")
    axes[1].set_xlabel("Alcool (%)")
    axes[1].set_ylabel("Punctaj (points)")

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"[OK] Scatter plots pentru relații individuale salvate ca: {output_file}")


# ======================================================
# 5. MAIN – RULAREA TUTUROR VIZUALIZĂRILOR
# ======================================================

if __name__ == "__main__":
    # 1) Barplot cu corelațiile cuvânt–preț/punctaj
    plot_word_price_points_barplot()

    # 2) Heatmap cu asocierea cuvânt–variety
    plot_word_variety_heatmap()

    # 3) Heatmap cu corelațiile numerice
    plot_numeric_correlation_heatmap()

    # 4) Scatter plots pentru relații individuale (price–points, alcohol–points)
    plot_scatter_relationships()

    print("\nToate graficele au fost generate.")
