import pandas as pd

df = pd.read_csv("heart.csv")

print("Average values grouped by target:\n")
print(df.groupby("target")[["age", "thalach", "oldpeak", "ca"]].mean())