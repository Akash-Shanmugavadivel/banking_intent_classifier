import joblib
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# Load trained model
ROOT = Path(__file__).parent.parent
DATASET = ROOT / "dataset"
artifact = joblib.load(ROOT / "production" / "banking_intent_model_v1" / "model.joblib")

model = artifact["model"]
intent_to_agent = artifact["intent_to_agent"]

# Load existing test dataset
df = pd.read_csv(DATASET / "targeted_confusion_test.csv")

# Predict intent and agent
df["predicted_intent"] = model.predict(df["text"])
df["predicted_agent"] = df["predicted_intent"].map(intent_to_agent)

# Calculate accuracy
intent_accuracy = accuracy_score(
    df["label"], df["predicted_intent"]
)

agent_accuracy = accuracy_score(
    df["agent"], df["predicted_agent"]
)

print(f"Intent Accuracy: {intent_accuracy:.2%}")
print(f"Agent Accuracy: {agent_accuracy:.2%}")

# Agent-level classification report
print("\nAgent Classification Report:")
print(classification_report(
    df["agent"],
    df["predicted_agent"],
    zero_division=0,
))


def generate_confusion_matrix(actual, predicted, title, filename):
    labels = sorted(set(actual) | set(predicted))

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=labels,
    )

    size = max(10, len(labels) * 0.35)

    plt.figure(figsize=(size, size))

    sns.heatmap(
        matrix,
        annot=len(labels) <= 30,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )

    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()

    return pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    )


# Intent-level confusion matrix
intent_matrix = generate_confusion_matrix(
    df["label"],
    df["predicted_intent"],
    "Intent Confusion Matrix",
    "intent_confusion_matrix.png",
)

# Agent-level confusion matrix
agent_matrix = generate_confusion_matrix(
    df["agent"],
    df["predicted_agent"],
    "Agent Confusion Matrix",
    "agent_confusion_matrix.png",
)

# Export matrices
intent_matrix.to_csv("intent_confusion_matrix.csv")
agent_matrix.to_csv("agent_confusion_matrix.csv")

# Incorrect intent predictions
intent_errors = df[
    df["label"] != df["predicted_intent"]
]

# Incorrect agent predictions
agent_errors = df[
    df["agent"] != df["predicted_agent"]
]

# Wrong intent but correct agent
routing_recovered = df[
    (df["label"] != df["predicted_intent"])
    & (df["agent"] == df["predicted_agent"])
]

intent_errors.to_csv("intent_errors.csv", index=False)
agent_errors.to_csv("agent_errors.csv", index=False)

routing_recovered.to_csv(
    "correct_agent_wrong_intent.csv",
    index=False,
)

print("\nError Analysis")
print("Total test samples:", len(df))
print("Incorrect intents:", len(intent_errors))
print("Incorrect agents:", len(agent_errors))
print("Wrong intent but correct agent:", len(routing_recovered))

# Most frequently confused intents
print("\nTop 20 Confused Intent Pairs:")

print(
    intent_errors
    .groupby(["label", "predicted_intent"])
    .size()
    .sort_values(ascending=False)
    .head(20)
)
