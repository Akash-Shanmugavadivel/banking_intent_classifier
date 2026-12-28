"""Evaluate the local DistilBERT classifier on mapped Bitext banking queries."""
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).parent.parent
MODEL_DIR = ROOT / "models" / "banking-distilbert"
LOCAL_DATA = ROOT / "dataset" / "banking_dataset.csv"
OUTPUT_DIR = ROOT / "results"
DATASET_URL = (
    "hf://datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset/"
    "bitext-retail-banking-llm-chatbot-training-dataset.parquet"
)

# Only map labels whose meanings align with the existing 112-intent taxonomy.
HF_TO_LOCAL = {
    "activate_card": "activate_my_card",
    "check_recent_transactions": "transactions",
    "close_account": "terminate_account",
    "find_ATM": "atm_support",
    "make_transfer": "transfer",
    "cancel_transfer": "cancel_transfer",
    "recover_swallowed_card": "card_swallowed",
    "check_current_balance_on_card": "balance",
    "check_card_annual_fee": "card_payment_fee_charged",
    "dispute_ATM_withdrawal": "cash_withdrawal_not_recognised",
    "get_password": "passcode_forgotten",
}
SAMPLES_PER_INTENT = 200
BATCH_SIZE = 32


def main():
    hf = pd.read_parquet(DATASET_URL)
    hf["expected_intent"] = hf["intent"].map(HF_TO_LOCAL)
    benchmark = hf.dropna(subset=["expected_intent"]).copy()

    # Exclude exact texts already present in local training data.
    seen_text = set(pd.read_csv(LOCAL_DATA)["text"].str.casefold())
    benchmark = benchmark[~benchmark["instruction"].str.casefold().isin(seen_text)].copy()
    benchmark = (
        benchmark.groupby("expected_intent", group_keys=False)
        .apply(lambda group: group.sample(min(len(group), SAMPLES_PER_INTENT), random_state=42))
        .reset_index(drop=True)
    )
    # Recent pandas versions omit the grouping column from apply() output.
    benchmark["expected_intent"] = benchmark["intent"].map(HF_TO_LOCAL)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()
    intent_to_agent = json.loads((MODEL_DIR / "intent_to_agent.json").read_text(encoding="utf-8"))

    predictions, confidences = [], []
    queries = benchmark["instruction"].tolist()
    with torch.inference_mode():
        for start in range(0, len(queries), BATCH_SIZE):
            tokens = tokenizer(
                queries[start:start + BATCH_SIZE],
                return_tensors="pt", padding=True, truncation=True, max_length=128,
            ).to(device)
            probabilities = torch.softmax(model(**tokens).logits, dim=-1)
            scores, indexes = probabilities.max(dim=-1)
            predictions.extend(model.config.id2label[int(index)] for index in indexes)
            confidences.extend(float(score) for score in scores)

    benchmark["predicted_intent"] = predictions
    benchmark["predicted_agent"] = [intent_to_agent[intent] for intent in predictions]
    benchmark["confidence"] = [round(value, 4) for value in confidences]
    benchmark["correct"] = benchmark["expected_intent"] == benchmark["predicted_intent"]
    OUTPUT_DIR.mkdir(exist_ok=True)
    benchmark.to_csv(OUTPUT_DIR / "hf_bitext_mapped_predictions.csv", index=False)

    mapped_labels = sorted(benchmark["expected_intent"].unique())
    metrics = {
        "evaluation_rows": len(benchmark),
        "mapped_intents": mapped_labels,
        "intent_accuracy": accuracy_score(benchmark["expected_intent"], predictions),
        "mapped_intent_f1_macro": f1_score(
            benchmark["expected_intent"], predictions, labels=mapped_labels,
            average="macro", zero_division=0,
        ),
        "predictions_outside_mapped_taxonomy": int(
            (~benchmark["predicted_intent"].isin(mapped_labels)).sum()
        ),
        "mean_confidence": sum(confidences) / len(confidences),
        "excluded_exact_training_texts": int((hf["instruction"].str.casefold().isin(seen_text)).sum()),
    }
    (OUTPUT_DIR / "hf_bitext_mapped_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
