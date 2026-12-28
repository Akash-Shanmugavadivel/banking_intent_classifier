"""Run local inference using a fine-tuned banking DistilBERT model."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).parent.parent
DEFAULT_MODEL = ROOT / "models" / "banking-distilbert"


def classify(text, model, tokenizer, intent_to_agent, device):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(**inputs).logits, dim=-1)[0]
    index = int(probabilities.argmax())
    intent = model.config.id2label[index]
    return {"intent": intent, "agent": intent_to_agent[intent], "confidence": round(float(probabilities[index]), 4)}


parser = argparse.ArgumentParser()
parser.add_argument("text", nargs="+", help="Customer message to classify")
parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
args = parser.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device).eval()
intent_to_agent = json.loads((args.model_dir / "intent_to_agent.json").read_text(encoding="utf-8"))
print(json.dumps(classify(" ".join(args.text), model, tokenizer, intent_to_agent, device)))
