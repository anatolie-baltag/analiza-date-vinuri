import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# ==========================
# SETĂRI GENERALE
# ==========================

st.set_page_config(
    page_title="Wine Analytics App",
    layout="wide"
)

sns.set(style="whitegrid")


# ==========================
# FUNCȚII DE ÎNCĂRCARE DATE
# ==========================

@st.cache_data
def load_main_data():
    """
    Încarcă datasetul principal standardizat.
    """
    df = pd.read_csv("preprocessing_with_value_ratio.csv", encoding="utf-8")

    # Conversie la numeric acolo unde este cazul
    numeric_cols = ["price", "points", "alcohol", "price_quality_ratio"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Asigurare tip string pentru coloanele categoriale
    for col in ["country", "province", "category", "variety", "description"]:
        if col in df.columns:
            df[col] = df[col].astype(str)

    return df


@st.cache_data
def load_word_price_points_corr():
    """
    Încărcare rezultate pentru analiza de corelare
    a top 50 cuvinte cu prețul și punctajul.
    """
    try:
        return pd.read_csv("word_price_points_correlation_top50.csv", encoding="utf-8")
    except FileNotFoundError:
        return None


@st.cache_data
def load_word_variety_assoc():
    """
    Încărcare rezultate pentru asocierea cuvinte–variety.
    """
    try:
        return pd.read_csv("word_variety_association_top50.csv", encoding="utf-8")
    except FileNotFoundError:
        return None


# ==========================
# SEGMENTARE AVANSATĂ DUPĂ RAPORT PREȚ–CALITATE
# ==========================

def add_value_segment_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creează o coloană categorială ('value_segment') bazată pe price_quality_ratio:
        - Top 10%       (cele mai bune valori)
        - Above average
        - Average
        - Poor value    (cele mai slabe 10%)
    """
    df = df.copy()
    if "price_quality_ratio" not in df.columns:
        df["price_quality_ratio"] = df["points"] / df["price"]

    ratio = df["price_quality_ratio"].dropna()
    if ratio.empty:
        df["value_segment"] = "Unknown"
        return df

    q10 = ratio.quantile(0.10)
    q50 = ratio.quantile(0.50)
    q90 = ratio.quantile(0.90)

    conditions = [
        df["price_quality_ratio"] >= q90,
        (df["price_quality_ratio"] >= q50) & (df["price_quality_ratio"] < q90),
        (df["price_quality_ratio"] >= q10) & (df["price_quality_ratio"] < q50),
        df["price_quality_ratio"] < q10
    ]
    labels = ["Top 10%", "Above average", "Average", "Poor value"]

    df["value_segment"] = np.select(conditions, labels, default="Unknown")
    return df


# ==========================
# APLICAREA FILTRELOR
# (doar pentru secțiunea "Explorare date")
# ==========================

def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplică toate filtrele definite în sidebar asupra DataFrame-ului.
    Filtrele sunt folosite doar în secțiunea 'Explorare date'.
    """
    df_filtered = df.copy()

    # ---- Filtru țară (country) ----
    countries = sorted(df_filtered["country"].dropna().unique().tolist())
    selected_countries = st.sidebar.multiselect(
        "Țară (country)",
        options=countries,
        default=[]
    )
    if selected_countries:
        df_filtered = df_filtered[df_filtered["country"].isin(selected_countries)]

    # ---- Filtru soi (variety) ----
    varieties = sorted(df_filtered["variety"].dropna().unique().tolist())
    selected_varieties = st.sidebar.multiselect(
        "Soi de struguri (variety)",
        options=varieties,
        default=[]
    )
    if selected_varieties:
        df_filtered = df_filtered[df_filtered["variety"].isin(selected_varieties)]

    # ---- Filtru categorie (category) ----
    categories = sorted(df_filtered["category"].dropna().unique().tolist())
    selected_categories = st.sidebar.multiselect(
        "Categorie (category)",
        options=categories,
        default=[]
    )
    if selected_categories:
        df_filtered = df_filtered[df_filtered["category"].isin(selected_categories)]

    # ---- Filtru numeric: price ----
    if df_filtered["price"].notna().any():
        min_price = float(df_filtered["price"].min())
        max_price = float(df_filtered["price"].max())
        price_range = st.sidebar.slider(
            "Preț (price)",
            min_value=min_price,
            max_value=max_price,
            value=(min_price, max_price)
        )
        df_filtered = df_filtered[
            (df_filtered["price"] >= price_range[0]) &
            (df_filtered["price"] <= price_range[1])
        ]

    # ---- Filtru numeric: points ----
    if df_filtered["points"].notna().any():
        min_points = float(df_filtered["points"].min())
        max_points = float(df_filtered["points"].max())
        points_range = st.sidebar.slider(
            "Punctaj (points)",
            min_value=min_points,
            max_value=max_points,
            value=(min_points, max_points),
            step=1.0
        )
        df_filtered = df_filtered[
            (df_filtered["points"] >= points_range[0]) &
            (df_filtered["points"] <= points_range[1])
        ]

    # ---- Filtru numeric: alcohol ----
    if "alcohol" in df_filtered.columns:
        alc_range = st.sidebar.slider(
            "Alcool (%)",
            min_value=0.0,
            max_value=15.0,
            value=(0.0, 15.0),
            step=0.1
        )
        df_filtered = df_filtered[
            (df_filtered["alcohol"] >= alc_range[0]) &
            (df_filtered["alcohol"] <= alc_range[1])
        ]

    # ---- Căutare liberă în descriere (description) ----
    search_text = st.sidebar.text_input(
        "Căutare în descriere (description)",
        value=""
    )
    if search_text.strip():
        df_filtered = df_filtered[
            df_filtered["description"].str.contains(search_text, case=False, na=False)
        ]

    # ---- Filtru segmentare avansată (value_segment) ----
    segment_options = ["Toate", "Top 10%", "Above average", "Average", "Poor value"]
    selected_segment = st.sidebar.selectbox(
        "Segment raport preț–calitate",
        options=segment_options,
        index=0
    )
    if selected_segment != "Toate":
        df_filtered = df_filtered[df_filtered["value_segment"] == selected_segment]

    return df_filtered


# ==========================
# SECȚIUNE: EXPLORARE DATE
# ==========================

def page_data_explorer(df_filtered: pd.DataFrame):
    st.header("Explorare date")

    st.write(
        f"Număr de înregistrări după aplicarea filtrelor: **{len(df_filtered)}**"
    )

    st.dataframe(df_filtered.head(200))

    with st.expander("Statisticile de bază pentru subsetul filtrat"):
        st.write(df_filtered[["price", "points", "alcohol", "price_quality_ratio"]].describe())


# ==========================
# SECȚIUNE: VIZUALIZĂRI
# (toate vizualizările într-o singură secțiune, selectate din dropdown)
# ==========================

def page_visualizations(df: pd.DataFrame):
    st.header("Vizualizari")

    if df.empty:
        st.warning("Nu există date disponibile pentru vizualizări.")
        return

    word_corr = load_word_price_points_corr()
    word_variety = load_word_variety_assoc()

    viz_options = [
        "Word correlation: preț și punctaj",
        "Word correlation: cuvinte vs soiuri",
        "Histograma punctajelor",
        "Preț mediu pe țară",
        "Stacked bar: categorie × provincie",
        "Heatmap corelații numerice",
        "Scatter plots statice",
        "Scatter interactiv: price vs points"
    ]

    selected_viz = st.selectbox(
        "Alege vizualizarea",
        options=viz_options
    )

    # ---- 1. Word correlation cu preț și punctaj ----
    if selected_viz == "Word correlation: preț și punctaj":
        st.subheader("Corelația celor mai frecvente cuvinte cu prețul și punctajul")

        if word_corr is None:
            st.warning("Fișierul 'word_price_points_correlation_top50.csv' nu a fost găsit.")
        else:
            df_wc = word_corr.copy()
            if "doc_count" in df_wc.columns:
                df_wc = df_wc.sort_values("doc_count", ascending=False)

            fig, ax = plt.subplots(figsize=(16, 7))

            x = np.arange(len(df_wc))
            width = 0.4

            words = df_wc["word"].astype(str).tolist()
            corr_price = df_wc["corr_with_price"].values
            corr_points = df_wc["corr_with_points"].values

            ax.bar(x - width / 2, corr_price, width, label="Corelație cu prețul", alpha=0.8)
            ax.bar(x + width / 2, corr_points, width, label="Corelație cu punctajul", alpha=0.8)

            ax.set_title("Corelația celor 50 de cuvinte cele mai frecvente cu prețul și ratingul")
            ax.set_xlabel("Cuvânt")
            ax.set_ylabel("Coeficient de corelație (Pearson)")
            ax.set_xticks(x)
            ax.set_xticklabels(words, rotation=60, ha="right")
            ax.axhline(0, color="black", linewidth=0.8)
            ax.legend()

            st.pyplot(fig)

            st.markdown("Tabel cu rezultatele numerice")
            st.dataframe(df_wc)

    # ---- 2. Word correlation cu variety ----
    elif selected_viz == "Word correlation: cuvinte vs soiuri":
        st.subheader("Heatmap – asocierea cuvintelor cu soiurile de vin (variety)")

        if word_variety is None:
            st.warning("Fișierul 'word_variety_association_top50.csv' nu a fost găsit.")
        else:
            df_wv = word_variety.copy()

            top_varieties = st.slider("Număr maxim de soiuri afișate", 5, 25, 15)

            if "docs_in_variety" in df_wv.columns:
                variety_order = (
                    df_wv.groupby("variety")["docs_in_variety"]
                    .max()
                    .sort_values(ascending=False)
                    .head(top_varieties)
                    .index.tolist()
                )
                df_wv = df_wv[df_wv["variety"].isin(variety_order)]
            else:
                variety_order = (
                    df_wv["variety"].value_counts().head(top_varieties).index.tolist()
                )
                df_wv = df_wv[df_wv["variety"].isin(variety_order)]

            heat_df = df_wv.pivot_table(
                index="word",
                columns="variety",
                values="share_in_variety",
                aggfunc="mean"
            )

            heat_df = heat_df[variety_order]
            heat_df = heat_df.fillna(0)

            fig2, ax2 = plt.subplots(figsize=(16, 10))
            sns.heatmap(
                heat_df,
                cmap="viridis",
                linewidths=0.5,
                linecolor="lightgray",
                ax=ax2
            )
            ax2.set_title("Asocierea top 50 cuvinte cu soiurile de vin (variety)")
            ax2.set_xlabel("Variety")
            ax2.set_ylabel("Cuvânt")

            st.pyplot(fig2)

            st.markdown("Tabel cu asocierea cuvânt–variety")
            st.dataframe(df_wv.head(500))

    # ---- 3. Histograma punctajelor ----
    elif selected_viz == "Histograma punctajelor":
        st.subheader("Distribuția punctajelor (points)")
        points = df["points"].dropna()

        if points.empty:
            st.info("Nu există valori pentru 'points' în setul de date.")
        else:
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.histplot(points, bins=20, kde=True, ax=ax)
            ax.set_title("Distribuția punctajelor (points)")
            ax.set_xlabel("Punctaj")
            ax.set_ylabel("Frecvență")
            st.pyplot(fig)

    # ---- 4. Preț mediu pe țară ----
    elif selected_viz == "Preț mediu pe țară":
        st.subheader("Preț mediu pe țară (country)")

        tmp = df[["country", "price"]].dropna()
        if tmp.empty:
            st.info("Nu există date suficiente pentru preț/țară.")
        else:
            counts = tmp["country"].value_counts()
            min_count = st.slider("Minimum număr de vinuri per țară", 5, 100, 30)
            valid_countries = counts[counts >= min_count].index
            tmp = tmp[tmp["country"].isin(valid_countries)]

            if tmp.empty:
                st.info("Nu există țări care să satisfacă pragul ales.")
            else:
                mean_price = (
                    tmp.groupby("country")["price"]
                    .mean()
                    .sort_values(ascending=False)
                    .reset_index()
                )

                fig2, ax2 = plt.subplots(figsize=(12, 6))
                sns.barplot(data=mean_price, x="country", y="price", ax=ax2)
                ax2.set_title("Prețul mediu al vinurilor pe țară")
                ax2.set_xlabel("Țară")
                ax2.set_ylabel("Preț mediu")
                plt.setp(ax2.get_xticklabels(), rotation=45, ha="right")
                st.pyplot(fig2)

                st.markdown("Tabel preț mediu pe țară")
                st.dataframe(mean_price)

    # ---- 5. Stacked bar categorie × provincie ----
    elif selected_viz == "Stacked bar: categorie × provincie":
        st.subheader("Distribuția vinurilor pe categorii și provincii (stacked bar)")

        tmp = df[["province", "category"]].dropna()
        if tmp.empty:
            st.info("Nu există suficiente date pentru province/category.")
        else:
            top_provinces = st.slider("Număr maxim de provincii", 5, 30, 15)
            province_counts = tmp["province"].value_counts()
            main_provinces = province_counts.head(top_provinces).index

            tmp = tmp[tmp["province"].isin(main_provinces)]

            crosstab = pd.crosstab(tmp["province"], tmp["category"])
            crosstab = crosstab.loc[crosstab.sum(axis=1).sort_values(ascending=False).index]

            fig3, ax3 = plt.subplots(figsize=(14, 7))
            crosstab.plot(kind="bar", stacked=True, edgecolor="black", ax=ax3)
            ax3.set_title("Distribuția vinurilor pe categorii și provincii")
            ax3.set_xlabel("Provincie")
            ax3.set_ylabel("Număr de vinuri")
            plt.setp(ax3.get_xticklabels(), rotation=45, ha="right")
            ax3.legend(title="Categorie", bbox_to_anchor=(1.02, 1), loc="upper left")
            st.pyplot(fig3)

            st.markdown("Tabel frecvențe province × category")
            st.dataframe(crosstab)

    # ---- 6. Heatmap corelații numerice ----
    elif selected_viz == "Heatmap corelații numerice":
        st.subheader("Heatmap – corelații numerice")

        numeric_cols = ["price", "points", "alcohol", "price_quality_ratio"]
        cols_available = [c for c in numeric_cols if c in df.columns]

        if len(cols_available) < 2:
            st.info("Nu sunt suficiente coloane numerice pentru a calcula o matrice de corelație.")
        else:
            corr_mat = df[cols_available].corr(method="pearson")

            fig4, ax4 = plt.subplots(figsize=(8, 6))
            sns.heatmap(
                corr_mat,
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                vmin=-1,
                vmax=1,
                square=True,
                ax=ax4
            )
            ax4.set_title("Matricea corelațiilor numerice")
            st.pyplot(fig4)

            st.markdown("Tabel corelații numerice")
            st.dataframe(corr_mat)

    # ---- 7. Scatter plots statice ----
    elif selected_viz == "Scatter plots statice":
        st.subheader("Scatter plots statice")

        tmp = df[["price", "points", "alcohol"]].dropna()
        if tmp.empty:
            st.info("Nu există suficiente date pentru scatter plots.")
        else:
            fig5, axes = plt.subplots(1, 2, figsize=(14, 6))

            axes[0].scatter(tmp["price"], tmp["points"], alpha=0.4)
            axes[0].set_title("Relația dintre preț și punctaj")
            axes[0].set_xlabel("Preț (price)")
            axes[0].set_ylabel("Punctaj (points)")

            axes[1].scatter(tmp["alcohol"], tmp["points"], alpha=0.4)
            axes[1].set_title("Relația dintre alcool și punctaj")
            axes[1].set_xlabel("Alcool (%)")
            axes[1].set_ylabel("Punctaj (points)")

            st.pyplot(fig5)

    # ---- 8. Scatter interactiv ----
    elif selected_viz == "Scatter interactiv: price vs points":
        st.subheader("Scatter plot interactiv – price vs points, colorat după categorie")

        tmp = df[["price", "points", "category", "country", "province"]].dropna(subset=["price", "points"])
        if tmp.empty:
            st.info("Nu există date suficiente pentru a afișa scatter-ul interactiv.")
        else:
            fig6 = px.scatter(
                tmp,
                x="price",
                y="points",
                color="category",
                hover_data=["country", "province"],
                title="Relația dintre preț și punctaj (colorat după categorie)"
            )
            fig6.update_layout(
                xaxis_title="Preț (price)",
                yaxis_title="Punctaj (points)",
                legend_title="Categorie"
            )
            st.plotly_chart(fig6, use_container_width=True)


# ==========================
# MAIN APP
# ==========================

def main():
    st.title("Wine Analytics App")

    df = load_main_data()
    df = add_value_segment_column(df)

    st.sidebar.header("Filtre și secțiuni")

    page = st.sidebar.radio(
        "Alege secțiunea",
        ["Explorare date", "Vizualizari"]
    )

    if page == "Explorare date":
        st.sidebar.subheader("Filtre (disponibile doar pentru Explorare date)")
        df_filtered = apply_filters(df)
        page_data_explorer(df_filtered)
    else:
        st.sidebar.info("Filtrele sunt disponibile doar în secțiunea 'Explorare date'.")
        page_visualizations(df)


if __name__ == "__main__":
    main()
