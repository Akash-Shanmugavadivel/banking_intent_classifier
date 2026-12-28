"""Fine-tune DistilBERT locally for banking-intent classification."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

ROOT = Path(__file__).parent.parent
DATASET_PATH = ROOT / "dataset" / "banking_dataset.csv"
DEFAULT_OUTPUT = ROOT / "models" / "banking-distilbert"
MODEL_NAME = "distilbert-base-uncased"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=float, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume automatically from the latest checkpoint in --output-dir.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=Path,
        help="Resume from this specific checkpoint directory.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(42)
    df = pd.read_csv(DATASET_PATH).dropna(subset=["text", "label", "agent"]).copy()
    if df.groupby("label")["agent"].nunique().gt(1).any():
        raise ValueError("Every intent must map to exactly one agent.")

    labels = sorted(df["label"].unique())
    label_to_id = {label: index for index, label in enumerate(labels)}
    id_to_label = {index: label for label, index in label_to_id.items()}
    intent_to_agent = df.drop_duplicates("label").set_index("label")["agent"].to_dict()
    df["labels"] = df["label"].map(label_to_id)

    train_df, temporary_df = train_test_split(
        df, test_size=0.2, stratify=df["labels"], random_state=42
    )
    validation_df, test_df = train_test_split(
        temporary_df, test_size=0.5, stratify=temporary_df["labels"], random_state=42
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    def to_dataset(frame):
        return Dataset.from_pandas(frame[["text", "labels"]], preserve_index=False).map(tokenize, batched=True)

    train_dataset = to_dataset(train_df)
    validation_dataset = to_dataset(validation_df)
    test_dataset = to_dataset(test_df)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(labels), id2label=id_to_label, label2id=label_to_id
    )

    def compute_metrics(prediction):
        logits, actual = prediction
        predicted = np.argmax(logits, axis=1)
        return {
            "accuracy": accuracy_score(actual, predicted),
            "f1_macro": f1_score(actual, predicted, average="macro", zero_division=0),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # transformers 5.25 exposes warmup_steps, rather than warmup_ratio.
    warmup_steps = max(1, math.floor(
        len(train_dataset) / args.batch_size * args.epochs * 0.1
    ))
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        learning_rate=2e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=25,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    resume_checkpoint = None
    if args.resume_from_checkpoint:
        if not args.resume_from_checkpoint.is_dir():
            raise FileNotFoundError(f"Checkpoint not found: {args.resume_from_checkpoint}")
        resume_checkpoint = str(args.resume_from_checkpoint)
    elif args.resume:
        resume_checkpoint = get_last_checkpoint(str(args.output_dir))
        if resume_checkpoint is None:
            print("No checkpoint found; starting a new training run.")
        else:
            print(f"Resuming from checkpoint: {resume_checkpoint}")

    trainer.train(resume_from_checkpoint=resume_checkpoint)
    test_output = trainer.predict(test_dataset)
    predictions = np.argmax(test_output.predictions, axis=1)
    actual = test_df["labels"].to_numpy()
    predicted_intents = [id_to_label[int(index)] for index in predictions]
    predicted_agents = [intent_to_agent[intent] for intent in predicted_intents]

    metrics = {
        "intent_accuracy": accuracy_score(actual, predictions),
        "intent_f1_macro": f1_score(actual, predictions, average="macro", zero_division=0),
        "agent_accuracy": accuracy_score(test_df["agent"], predicted_agents),
        "train_rows": len(train_df), "validation_rows": len(validation_df), "test_rows": len(test_df),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    (args.output_dir / "intent_to_agent.json").write_text(json.dumps(intent_to_agent, indent=2), encoding="utf-8")
    (args.output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.output_dir / "test_classification_report.json").write_text(
        json.dumps(classification_report(actual, predictions, target_names=labels, output_dict=True, zero_division=0), indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
