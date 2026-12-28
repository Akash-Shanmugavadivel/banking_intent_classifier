"""Report recall and pairwise errors on the never-trained-on targeted test set."""
import joblib
import pandas as pd
from pathlib import Path
from sklearn.metrics import classification_report

ROOT = Path(__file__).parent.parent
DATASET = ROOT / "dataset"
artifact = joblib.load(ROOT / "production" / "banking_intent_model_v1" / "model.joblib")
test = pd.read_csv(DATASET / "targeted_confusion_test.csv")
test["predicted_intent"] = artifact["model"].predict(test["text"])
report = classification_report(test["label"], test["predicted_intent"], output_dict=True, zero_division=0)
labels = sorted(test["label"].unique())
pd.DataFrame(report).transpose().loc[labels, ["precision", "recall", "f1-score", "support"]].to_csv(DATASET / "targeted_per_intent_metrics.csv")
(test[test["label"] != test["predicted_intent"]]
 .groupby(["label", "predicted_intent"]).size().reset_index(name="count")
 .sort_values("count", ascending=False).to_csv(DATASET / "targeted_confusion_pairs.csv", index=False))
print(pd.read_csv(DATASET / "targeted_per_intent_metrics.csv").to_string(index=False))
