import pandas as pd

df = pd.read_csv("heart.csv")

for col in df.columns:
    print(col)
    print(sorted(df[col].unique()))
    print()