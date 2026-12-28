"""Train the remediated intent model without leaking the external holdout."""
import joblib
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).parent.parent
DATASET = ROOT / "dataset"
train = pd.read_csv(DATASET / "training_dataset_remediated.csv")
test = pd.read_csv(DATASET / "targeted_confusion_test.csv")
train = train[~train["text"].str.casefold().isin(set(test["text"].str.casefold()))].copy()
intent_to_agent = train.drop_duplicates("label").set_index("label")["agent"].to_dict()

model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, sublinear_tf=True)),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
])
search = GridSearchCV(
    model,
    {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [2, 3],
        "classifier__C": [1, 5, 10],
        "classifier__class_weight": [None, "balanced"],
    },
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring="f1_macro",
    n_jobs=1,
    pre_dispatch=1,
    verbose=2,
)
search.fit(train["text"], train["label"])
predicted = search.predict(test["text"])
predicted_agents = pd.Series(predicted).map(intent_to_agent)
print("Best parameters:", search.best_params_)
print(f"Best CV macro F1: {search.best_score_:.4f}")
print(f"Holdout intent accuracy: {accuracy_score(test['label'], predicted):.2%}")
print(f"Holdout agent accuracy: {accuracy_score(test['agent'], predicted_agents):.2%}")
print(classification_report(test["label"], predicted, zero_division=0))
joblib.dump({"model": search.best_estimator_, "intent_to_agent": intent_to_agent}, ROOT / "banking_intent_model.joblib")
