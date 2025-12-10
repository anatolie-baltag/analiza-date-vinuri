import pandas as pd

# 1. Încarcă setul de date standardizat (preprocessing.csv)
input_file = "preprocessing.csv"
df = pd.read_csv(input_file, encoding="utf-8")

# 2. Ne asigurăm că price și points sunt numerice
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["points"] = pd.to_numeric(df["points"], errors="coerce")

# 3. Creează variabila nouă: raport preț–calitate
df["price_quality_ratio"] = df["points"] / df["price"]

# 4. Afișează primele 20 de rânduri pentru verificare
print(df[["price", "points", "price_quality_ratio"]].head(20))

# 5. Salvează datasetul cu noua coloană
output_file = "preprocessing_with_value_ratio.csv"
df.to_csv(output_file, index=False, encoding="utf-8-sig")

print(f"\nFișierul cu raportul preț-calitate a fost salvat ca: {output_file}")
