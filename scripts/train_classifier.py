#!/usr/bin/env python
"""Train a Hugging Face text classifier for NewsIntel AI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--labels", required=True, help="Comma-separated label list")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--validation_split", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import numpy as np
        from datasets import load_dataset
        from sklearn.metrics import accuracy_score, f1_score
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit("Install requirements.txt before training classifiers") from exc

    labels = [label.strip() for label in args.labels.split(",") if label.strip()]
    if not labels:
        raise SystemExit("--labels must contain at least one label")
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for label, idx in label2id.items()}

    dataset = load_dataset("json", data_files=args.train_file, split="train")
    dataset = dataset.filter(lambda row: row.get("text") and row.get("label") in label2id)
    split = dataset.train_test_split(test_size=args.validation_split, seed=42)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize(batch):
        encoded = tokenizer(batch["text"], truncation=True, max_length=args.max_length)
        encoded["labels"] = [label2id[label] for label in batch["label"]]
        return encoded

    tokenized = split.map(tokenize, batched=True, remove_columns=split["train"].column_names)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(labels),
        label2id=label2id,
        id2label={str(key): value for key, value in id2label.items()},
    )

    def compute_metrics(pred):
        predictions = np.argmax(pred.predictions, axis=1)
        return {
            "accuracy": accuracy_score(pred.label_ids, predictions),
            "macro_f1": f1_score(pred.label_ids, predictions, average="macro"),
        }

    output_dir = Path(args.output_dir)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=50,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    (output_dir / "label_mapping.json").write_text(
        json.dumps(
            {
                "label2id": label2id,
                "id2label": {str(key): value for key, value in id2label.items()},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
