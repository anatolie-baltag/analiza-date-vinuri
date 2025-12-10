import pandas as pd
import re
from collections import Counter
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# ==========================
# 0. SETĂRI DE BAZĂ
# ==========================

INPUT_FILE = "preprocessing_with_value_ratio.csv"

OUTPUT_TOP_WORDS = "top50_words_description.csv"
OUTPUT_LEN_STATS = "description_length_stats.csv"
OUTPUT_WORDCLOUD = "description_top50_wordcloud.png"
OUTPUT_WORD_PRICE_POINTS = "word_price_points_correlation_top50.csv"
OUTPUT_WORD_VARIETY = "word_variety_association_top50.csv"

TOP_N_WORDS = 50


# ==========================
# 1. ÎNCĂRCARE SET DE DATE
# ==========================

df = pd.read_csv(INPUT_FILE, encoding="utf-8")
print("Fișier încărcat:", INPUT_FILE)
print("Dimensiune:", df.shape)

for col in ["description", "price", "points", "variety"]:
    if col not in df.columns:
        raise ValueError(f"Coloana '{col}' nu există în setul de date.")

# Conversie numerică pentru price și points
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["points"] = pd.to_numeric(df["points"], errors="coerce")

# Asigurăm text pentru description și variety
df["description"] = df["description"].fillna("").astype(str)
df["variety"] = df["variety"].fillna("").astype(str)


# ==========================
# 2. CURĂȚARE TEXT (DESCRIPTION)
# ==========================

def clean_text(text):
    """
    Curăță textul pentru analiza de cuvinte:
    - lowercase
    - elimină caractere non-alfabetice
    - elimină spațiile multiple
    """
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)  # păstrăm doar litere și spații
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["description_clean"] = df["description"].map(clean_text)


# ==========================
# 3. STOPWORDS (CUVINTE DE LEGĂTURĂ)
# ==========================

stopwords = {
    "and", "or", "but", "the", "a", "an", "with", "by", "of", "to", "in",
    "on", "for", "at", "from", "into", "over", "under", "above", "below",
    "is", "are", "was", "were", "be", "this", "that", "these", "those",
    "it", "its", "as", "about", "so", "if", "than", "then", "such", "also",
    "their", "they", "them", "he", "she", "we", "you", "your", "ours",
    "not", "no", "just", "very", "more", "most", "may", "might"
}


# ==========================
# 4. TOKENIZARE ȘI FRECVENȚĂ CUVINTE
#    (EXCLUDERE STOPWORDS ȘI CUVINTE DE LUNGIME 1, ex: 's')
# ==========================

tokens_per_doc = []
all_words = []

for desc in df["description_clean"]:
    words = desc.split()
    filtered = [w for w in words if w not in stopwords and len(w) > 1]
    tokens_per_doc.append(filtered)
    all_words.extend(filtered)

word_counts = Counter(all_words)

# Top 50 cuvinte
top_words_with_counts = word_counts.most_common(TOP_N_WORDS)
top_words = [w for w, c in top_words_with_counts]

# Salvăm top 50 în CSV
top_words_df = pd.DataFrame(top_words_with_counts, columns=["word", "count"])
top_words_df.to_csv(OUTPUT_TOP_WORDS, index=False, encoding="utf-8-sig")
print(f"\nTop {TOP_N_WORDS} cuvinte au fost salvate în:", OUTPUT_TOP_WORDS)
print(top_words_df.head(10))


# ==========================
# 5. LUNGIMEA DESCRIERILOR (CARACTERE + CUVINTE)
# ==========================

df["description_length_chars"] = df["description"].str.len()
df["description_length_words"] = df["description"].apply(lambda x: len(x.split()))

len_stats = pd.DataFrame({
    "mean_description_length_chars": [df["description_length_chars"].mean()],
    "median_description_length_chars": [df["description_length_chars"].median()],
    "std_description_length_chars": [df["description_length_chars"].std()],
    "mean_description_length_words": [df["description_length_words"].mean()],
    "median_description_length_words": [df["description_length_words"].median()],
    "std_description_length_words": [df["description_length_words"].std()]
})

len_stats.to_csv(OUTPUT_LEN_STATS, index=False, encoding="utf-8-sig")
print(f"\nStatistici pentru lungimea descrierilor salvate în: {OUTPUT_LEN_STATS}")
print(len_stats)


# ==========================
# 6. WORDCLOUD PENTRU TOP 50 CUVINTE
# ==========================

# Construim dict doar cu top 50 cuvinte și frecvențele lor
top50_freq_dict = {w: word_counts[w] for w in top_words}

wc = WordCloud(
    width=1600,
    height=800
)
wc.generate_from_frequencies(top50_freq_dict)

plt.figure(figsize=(16, 8))
plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.tight_layout()
plt.savefig(OUTPUT_WORDCLOUD, dpi=300)
plt.close()
print(f"\nWordCloud pentru top {TOP_N_WORDS} cuvinte a fost salvat ca: {OUTPUT_WORDCLOUD}")


# ==========================
# 7. CORELARE TOP 50 CUVINTE CU PREȚUL ȘI RATINGUL
# ==========================

results_price_points = []

# pentru acces ușor la tokeni per document ca set (prezență/absență)
tokens_per_doc_sets = [set(toks) for toks in tokens_per_doc]

for word in top_words:
    has_word = df.index.to_series().map(
        lambda i: 1 if word in tokens_per_doc_sets[i] else 0
    )

    tmp = pd.DataFrame({
        "price": df["price"],
        "points": df["points"],
        "has_word": has_word
    })

    sub = tmp[tmp["has_word"] == 1]

    if len(sub) == 0:
        continue

    doc_count = len(sub)

    mean_price = sub["price"].mean()
    median_price = sub["price"].median()
    mean_points = sub["points"].mean()
    median_points = sub["points"].median()

    corr_price = tmp["price"].corr(tmp["has_word"])
    corr_points = tmp["points"].corr(tmp["has_word"])

    results_price_points.append({
        "word": word,
        "doc_count": doc_count,
        "mean_price_with_word": mean_price,
        "median_price_with_word": median_price,
        "mean_points_with_word": mean_points,
        "median_points_with_word": median_points,
        "corr_with_price": corr_price,
        "corr_with_points": corr_points
    })

results_price_points_df = pd.DataFrame(results_price_points)
if not results_price_points_df.empty:
    results_price_points_df = results_price_points_df.sort_values(by="doc_count", ascending=False)

results_price_points_df.to_csv(OUTPUT_WORD_PRICE_POINTS, index=False, encoding="utf-8-sig")
print(f"\nCorelația cu prețul și punctajul pentru top {TOP_N_WORDS} cuvinte a fost salvată în: {OUTPUT_WORD_PRICE_POINTS}")
print(results_price_points_df.head(10))


# ==========================
# 8. ASOCIERE TOP 50 CUVINTE CU SOIURI (VARIETY)
# ==========================

# Vom calcula pentru fiecare (cuvânt, soi):
# - numărul de vinuri din soiul respectiv unde apare cuvântul
# - numărul total de vinuri din acel soi
# - proporția: vinuri cu cuvânt / vinuri totale în soi

results_variety = []

for word in top_words:
    has_word = df.index.to_series().map(
        lambda i: 1 if word in tokens_per_doc_sets[i] else 0
    )

    tmp = pd.DataFrame({
        "variety": df["variety"],
        "has_word": has_word
    })

    # grupăm pe soi
    grp = tmp.groupby("variety")["has_word"].agg(["sum", "count"]).reset_index()
    grp.columns = ["variety", "docs_with_word", "docs_in_variety"]

    grp["word"] = word
    grp["share_in_variety"] = grp["docs_with_word"] / grp["docs_in_variety"]

    results_variety.append(grp)

if results_variety:
    word_variety_df = pd.concat(results_variety, ignore_index=True)
else:
    word_variety_df = pd.DataFrame(columns=["word", "variety", "docs_with_word", "docs_in_variety", "share_in_variety"])

# reordonăm coloanele
if not word_variety_df.empty:
    word_variety_df = word_variety_df[["word", "variety", "docs_with_word", "docs_in_variety", "share_in_variety"]]

word_variety_df.to_csv(OUTPUT_WORD_VARIETY, index=False, encoding="utf-8-sig")
print(f"\nAsocierea top {TOP_N_WORDS} cuvinte cu soiurile (variety) a fost salvată în: {OUTPUT_WORD_VARIETY}")
print(word_variety_df.head(10))
