import pandas as pd

url = "hf://datasets/yuvraj17/banking-qa-dataset/data/train-00000-of-00001.parquet"

df = pd.read_csv("N:\\CODE\\my_utils\\code\\banking_qa_dataset.csv")

# df.to_csv("banking_qa_dataset.csv", index=False, encoding="utf-8")
df[["input"]].to_csv("inputs.csv", index=False)
print(f"Total rows: {len(df)}")
print(f"Columns: {df.columns.tolist()}")
print(df.head())
