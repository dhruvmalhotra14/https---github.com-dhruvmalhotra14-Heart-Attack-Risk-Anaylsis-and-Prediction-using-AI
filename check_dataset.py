import pandas as pd

df = pd.read_csv("heart.csv")

print(df.head(10))

for col in ["cp", "restecg", "slope", "thal"]:
    print(f"\n{col}")
    print(df[col].value_counts().sort_index())