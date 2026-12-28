"""Batch-infer real customer queries with the trained DistilBERT model."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).parent.parent
DEFAULT_MODEL = ROOT / "models" / "banking-distilbert"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path(__file__).parent / "inputs.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "real_test_predictions.csv")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main():
    args = parse_args()
    data = pd.read_csv(args.input)
    text_column = "text" if "text" in data.columns else "input" if "input" in data.columns else None
    if text_column is None:
        raise ValueError("Input CSV needs a 'text' or 'input' column.")
    if data[text_column].isna().any():
        raise ValueError("Input CSV contains blank customer queries.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device).eval()
    intent_to_agent = json.loads((args.model_dir / "intent_to_agent.json").read_text(encoding="utf-8"))

    intents, confidences = [], []
    queries = data[text_column].astype(str).tolist()
    with torch.inference_mode():
        for start in range(0, len(queries), args.batch_size):
            batch = queries[start:start + args.batch_size]
            inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            probabilities = torch.softmax(model(**inputs).logits, dim=-1)
            scores, indexes = probabilities.max(dim=-1)
            intents.extend(model.config.id2label[int(index)] for index in indexes)
            confidences.extend(float(score) for score in scores)

    results = data.copy()
    results["predicted_intent"] = intents
    results["predicted_agent"] = [intent_to_agent[intent] for intent in intents]
    results["confidence"] = [round(value, 4) for value in confidences]
    results["review_required"] = results["confidence"] < 0.60
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(f"Predicted queries: {len(results)}")
    print(f"Low-confidence predictions (<0.60): {results['review_required'].sum()}")
    if "intent" in results.columns:
        metrics = {
            "intent_accuracy": accuracy_score(results["intent"], results["predicted_intent"]),
            "intent_f1_macro": f1_score(
                results["intent"], results["predicted_intent"], average="macro", zero_division=0
            ),
            "agent_accuracy": accuracy_score(results["agent"], results["predicted_agent"]),
        }
        (args.output.parent / "real_test_metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        print(json.dumps(metrics, indent=2))
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
