import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# ==========================
# SETĂRI GENERALE
# ==========================

INPUT_FILE = "preprocessing_with_value_ratio.csv"

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12
sns.set(style="whitegrid")


def load_data(input_file: str) -> pd.DataFrame:
    """
    Încarcă setul de date și se asigură că principalele coloane sunt în format numeric/text adecvat.
    """
    df = pd.read_csv(input_file, encoding="utf-8")

    # Conversii numerice sigure
    for col in ["price", "points", "alcohol", "price_quality_ratio"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Ne asigurăm că variabilele categoriale sunt string-uri
    for col in ["country", "province", "category"]:
        if col in df.columns:
            df[col] = df[col].astype(str)

    print("Date încărcate din:", input_file)
    print("Dimensiune:", df.shape)
    return df


# ==========================
# 1. HISTOGRAMĂ – DISTRIBUȚIA PUNCTAJELOR (POINTS)
# ==========================

def plot_points_histogram(df: pd.DataFrame,
                          output_file: str = "hist_points.png") -> None:
    """
    Creează o histogramă a distribuției punctajelor (points).
    """
    points = df["points"].dropna()

    plt.figure(figsize=(10, 6))
    sns.histplot(points, bins=20, kde=True)
    plt.title("Distribuția punctajelor (points)")
    plt.xlabel("Punctaj (points)")
    plt.ylabel("Frecvență")
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"[OK] Histograma punctajelor a fost salvată ca: {output_file}")


# ==========================
# 2. BARPLOT – PREȚ MEDIU PE ȚARĂ (COUNTRY)
# ==========================

def plot_mean_price_by_country(df: pd.DataFrame,
                               output_file: str = "bar_mean_price_by_country.png",
                               min_count: int = 30) -> None:
    """
    Creează un barplot pentru prețul mediu pe țară.
    Filtrăm țările cu cel puțin min_count vinuri pentru lizibilitate.
    """
    tmp = df[["country", "price"]].dropna()

    # număr de vinuri per țară
    counts = tmp["country"].value_counts()
    valid_countries = counts[counts >= min_count].index

    tmp = tmp[tmp["country"].isin(valid_countries)]

    mean_price = (
        tmp.groupby("country")["price"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )

    plt.figure(figsize=(12, 6))
    sns.barplot(data=mean_price, x="country", y="price")
    plt.title(f"Prețul mediu al vinurilor pe țară (min {min_count} vinuri / țară)")
    plt.xlabel("Țară")
    plt.ylabel("Preț mediu")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"[OK] Barplot preț mediu pe țară salvat ca: {output_file}")


# ==========================
# 3. STACKED BAR CHART – DISTRIBUȚIA VINURILOR PE CATEGORIE ȘI PROVINCIE
# ==========================

def plot_stacked_bar_category_by_province(
        df: pd.DataFrame,
        output_file: str = "stacked_category_by_province.png",
        top_provinces: int = 15) -> None:
    """
    Creează un stacked bar chart care arată distribuția vinurilor după
    categorie (category) și provincie (province).

    Pentru lizibilitate, se afișează doar top_provinces provincii după numărul
    total de vinuri.
    """
    tmp = df[["province", "category"]].dropna()

    # Alegem doar cele mai frecvente provincii
    province_counts = tmp["province"].value_counts()
    main_provinces = province_counts.head(top_provinces).index

    tmp = tmp[tmp["province"].isin(main_provinces)]

    # Tabel de frecvență: province × category
    crosstab = pd.crosstab(tmp["province"], tmp["category"])

    # Sortăm provinciile după numărul total de vinuri (sumă pe rând)
    crosstab = crosstab.loc[crosstab.sum(axis=1).sort_values(ascending=False).index]

    # Plot stacked bar
    ax = crosstab.plot(kind="bar",
                       stacked=True,
                       figsize=(14, 7),
                       edgecolor="black")

    plt.title("Distribuția vinurilor pe categorii și provincii (stacked bar)")
    plt.xlabel("Provincie")
    plt.ylabel("Număr de vinuri")
    plt.xticks(rotation=45, ha="right")
    plt.legend(title="Categorie", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"[OK] Stacked bar chart categorie × provincie salvat ca: {output_file}")


# ==========================
# 4. SCATTER PLOT INTERACTIV – PRICE vs POINTS COLORAT DUPĂ CATEGORY
# ==========================

def plot_interactive_scatter_price_points_category(
        df: pd.DataFrame,
        output_file: str = "interactive_scatter_price_points_category.html") -> None:
    """
    Creează un scatter plot interactiv (folosind Plotly) care arată relația
    dintre price și points, colorat în funcție de category.

    Rezultatul este salvat ca fișier HTML, care poate fi deschis în browser.
    """
    tmp = df[["price", "points", "category", "country", "province"]].dropna(subset=["price", "points"])

    fig = px.scatter(
        tmp,
        x="price",
        y="points",
        color="category",
        hover_data=["country", "province"],
        title="Relația dintre preț și punctaj, colorat după categorie",
    )

    fig.update_layout(
        xaxis_title="Preț (price)",
        yaxis_title="Punctaj (points)",
        legend_title="Categorie"
    )

    fig.write_html(output_file)
    print(f"[OK] Scatter plot interactiv salvat ca fișier HTML: {output_file}")
    print("Deschide fișierul în browser pentru a interacționa cu graficul.")


# ==========================
# MAIN – RULAREA TUTUROR VIZUALIZĂRILOR
# ==========================

if __name__ == "__main__":
    df = load_data(INPUT_FILE)

    # 1) Histograma punctajelor
    plot_points_histogram(df)

    # 2) Barplot preț mediu pe țară
    plot_mean_price_by_country(df)

    # 3) Stacked bar chart categorie × provincie
    plot_stacked_bar_category_by_province(df)

    # 4) Scatter interactiv price vs points, colorat după category
    plot_interactive_scatter_price_points_category(df)

    print("\nToate vizualizările au fost generate.")
