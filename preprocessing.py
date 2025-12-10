import re
import pandas as pd

# ==========================
# 0. SETĂRI DE BAZĂ
# ==========================

INPUT_FILE = "csv - Copy of reduced_cleaned_wine_data.xlsx - Sheet 1.csv"
OUTPUT_FILE = "preprocessing.csv"


# ==========================
# 1. ÎNCĂRCARE FIȘIER INIȚIAL (UTF-8)
# ==========================

df = pd.read_csv(
    INPUT_FILE,
    sep=None,
    engine="python",
    encoding="utf-8",
    on_bad_lines="skip"
)

print("Fișierul inițial a fost încărcat.")
print("Dimensiune inițială:", df.shape)

# În fișier, primul rând după citire este header-ul real
df.columns = df.iloc[0]
df = df[1:].reset_index(drop=True)

print("Dimensiune după setarea header-ului real:", df.shape)


# ==========================
# 2. TRATAREA VALORILOR LIPSĂ
#    - NaN (deja există)
#    - celule goale
#    - "-" (considerat valoare lipsă, DAR în 'title' devine 'Unknown')
# ==========================

# 2.1. În coloana 'title', înlocuim explicit '-' cu 'Unknown'
if "title" in df.columns:
    df["title"] = df["title"].fillna("")
    df["title"] = df["title"].replace("-", "Unknown")

# 2.2. În restul coloanelor:
# - celule goale / doar spații -> NaN
# - "-" -> NaN
df = df.replace(r"^\s*$", pd.NA, regex=True)
df = df.replace("-", pd.NA)

# 2.3. Afișăm numărul de valori lipsă pe coloană
missing_counts = df.isna().sum()
print("\nNumăr de valori lipsă pe coloană (după prelucrare):")
print(missing_counts)


# ==========================
# 3. IDENTIFICAREA ȘI ELIMINAREA RANDURILOR DUPLICATE
#    - Duplicate = toate coloanele identice
# ==========================

duplicates_mask = df.duplicated(keep="first")
num_duplicates = duplicates_mask.sum()

print(f"\nNumăr de rânduri duplicate (toate coloanele identice): {num_duplicates}")

# Eliminăm rândurile duplicate
df = df[~duplicates_mask].reset_index(drop=True)
print("Dimensiune după eliminarea duplicatelor:", df.shape)


# ==========================
# 4. CONVERSIA COLOANELOR NUMERICE ÎN float64
#    - Detectăm automat coloanele care pot fi numerice
# ==========================

numeric_cols_converted = []

for col in df.columns:
    try:
        converted = pd.to_numeric(df[col], errors="coerce")
        # Considerăm coloană numerică dacă >50% din valori pot fi convertite
        non_na_ratio = converted.notna().sum() / len(converted)
        if converted.notna().sum() > 0 and non_na_ratio > 0.5:
            df[col] = converted.astype("float64")
            numeric_cols_converted.append(col)
    except Exception:
        continue

print("\nColoane convertite la numeric (float64):")
print(numeric_cols_converted)


# ==========================
# 5. REPARARE MOJIBAKE ÎN TOATE COLOANELE TEXT
#    (GÃ©rard -> Gérard, RosÃ© -> Rosé etc.)
# ==========================

MOJIBAKE_MARKERS = ["Ã", "Ð", "Ñ", "Å", "Â", "¤", "¢"]

def looks_broken(s: str) -> bool:
    if not isinstance(s, str):
        return False
    return any(m in s for m in MOJIBAKE_MARKERS)

def fix_mojibake(value):
    """
    Repară texte de tip 'GÃ©rard', 'RosÃ©', 'MÃ¼ller', 'dÐ³Ñ˜o' etc.
    Ideea: textul actual este rezultatul decodării greșite UTF-8 ca Latin-1.
    Încercăm value.encode('latin1').decode('utf-8').
    """
    if pd.isna(value):
        return value
    s = str(value)
    if not looks_broken(s):
        return s
    try:
        fixed = s.encode("latin1").decode("utf-8")
        return fixed
    except UnicodeError:
        return s

# aplicăm repararea pe toate coloanele de tip object
object_cols = df.select_dtypes(include=["object"]).columns.tolist()
print("\nColoane text pe care se aplică repararea mojibake:")
print(object_cols)

for col in object_cols:
    df[col] = df[col].map(fix_mojibake)


# ==========================
# 6. FUNCȚIE DE NORMALIZARE TEXT (PENTRU MAPPING)
# ==========================

def normalize_text(s: str) -> str:
    """
    Normalizează textul:
    - lowercase
    - elimină spațiile de la margini și spațiile multiple
    - elimină simboluri și punctuație nerelevantă
      (rămân doar litere, cifre, spații și underscore)
    Funcționează corect pe UTF-8 (diacriticele sunt păstrate).
    """
    if pd.isna(s):
        return s
    s = str(s).lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s]", "", s)   # \w este unicode-aware
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ==========================
# 7. NORMALIZARE PE COLOANELE CATEGORICE CHEIE
# ==========================

cols_to_normalize = ["country", "category", "province", "variety"]

for col in cols_to_normalize:
    if col in df.columns:
        norm_col = f"{col}_norm"
        df[norm_col] = df[col].map(normalize_text)
    else:
        print(f"Atenție: coloana '{col}' nu există în fișier!")


# ==========================
# 8. MAPPING EXPLICIT – COUNTRY
# ==========================

country_map = {
    "us": "United States",
    "usa": "United States",
    "u s": "United States",
    "u s a": "United States",
    "united states of america": "United States",

    "bosnia herzegovina": "Bosnia and Herzegovina",

    "chine mainland": "China",
    "china mainland": "China",

    "north macedonia": "Macedonia",

    "russian federation": "Russia",
}


# ==========================
# 9. MAPPING EXPLICIT – CATEGORY
# ==========================

category_map = {
    "red": "Red",
    "white": "White",
    "sparkling": "Sparkling",
    "dessert": "Dessert",
    "portsherry": "Port/Sherry",
    "fortified": "Fortified",
    "orange": "Orange",

    # toate variantele pentru Rosé / Rose
    "rose": "Rose",
    "ros": "Rose",
    "rosé": "Rose",
    "rosã©": "Rose",
}


# ==========================
# 10. MAPPING EXPLICIT – PROVINCE
# ==========================

province_map = {
    "ardeche": "Ardèche",
    "etna rosso": "Etna",
    "languedoc roussillon": "Languedoc-Roussillon",
    "languedoc la clape": "La Clape",
    "maremma": "Maremma Toscana",
    "terre siciliane": "Sicilia",
    "valle central": "Valle Central",
    "veneto rosso": "Veneto",
    "columbia vally": "Columbia Valley",
    "columbia": "Columbia Valley",
    "central otago pinot": "Central Otago",
    "north coast red": "North Coast",
    "willamette pinot": "Willamette Valley",
    "uco": "Uco Valley",
    "costa toscana": "Toscana",
}


# ==========================
# 11. MAPPING EXPLICIT – VARIETY
# ==========================

variety_map = {
    # cabernet / barbera
    "cabernetsauvignon": "cabernet sauvignon",
    "barbera dasti": "barbera d’asti",

    # grenache
    "grenachelled": "grenache",

    # muscat
    "muscat blanc": "muscat",
    "muscat dalexandrie": "muscat",
    "muscat de frontignan": "muscat",
    "muscat de rivesaltes": "muscat",

    # pinot blanc
    "pinot blancgris": "pinot blanc",
    "pinot blancweissburgunder": "pinot blanc",

    # pinot meunier
    "meunier": "pinot meunier",
    "pinot meunier noir": "pinot meunier",

    # prosecco → glera
    "prosecco": "glera",

    # tintilia
    "tintilia del molise": "tintilia",

    # encoding reparat (după fix_mojibake)
    "carmenère cabernet sauvignon": "carmenère cabernet sauvignon",
    "cariñena garnacha": "cariñena garnacha",

    # blend-uri
    "parellada xarello": "parellada xarel-lo",
    "semillonsauvignon blanc": "sauvignon blanc semillon",
}


# ==========================
# 12. FUNCȚIE GENERICĂ PENTRU APLICARE MAPPING
# ==========================

def apply_mapping_to_column(df, col, mapping):
    norm_col = f"{col}_norm"
    if norm_col not in df.columns:
        print(f"Nu există coloană de normalizare pentru {col}, se sare peste.")
        return

    standardized = df[norm_col].map(lambda x: mapping.get(x, pd.NA))
    df[col] = standardized.where(standardized.notna(), df[col])


# ==========================
# 13. APLICARE MAPPING DIRECT ÎN COLOANELE ORIGINALE
# ==========================

if "country" in df.columns:
    apply_mapping_to_column(df, "country", country_map)

if "category" in df.columns:
    apply_mapping_to_column(df, "category", category_map)

if "province" in df.columns:
    apply_mapping_to_column(df, "province", province_map)

if "variety" in df.columns:
    apply_mapping_to_column(df, "variety", variety_map)


# ==========================
# 14. ȘTERGEM COLOANELE *_norm
# ==========================

norm_cols_to_drop = [f"{c}_norm" for c in cols_to_normalize if f"{c}_norm" in df.columns]
df.drop(columns=norm_cols_to_drop, inplace=True)

print("\nColoanele de normalizare au fost eliminate.")


# ==========================
# 15. SALVARE DATASET FINAL STANDARDIZAT
# ==========================

df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
print(f"\nFișierul final standardizat a fost salvat ca: {OUTPUT_FILE}")
print("Fișier pentru analizele ulterioare.")
