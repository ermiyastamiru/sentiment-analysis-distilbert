"""Fine-tune DistilBERT for binary sentiment classification (IMDB by default)."""
import argparse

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

MODEL = "distilbert-base-uncased"


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds), "f1": f1_score(labels, preds)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="imdb")
    p.add_argument("--train-size", type=int, default=5000, help="subsample for a quick run")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--out", default="sentiment-model")
    args = p.parse_args()

    ds = load_dataset(args.dataset)
    train = ds["train"].shuffle(seed=42).select(range(args.train_size))
    test = ds["test"].shuffle(seed=42).select(range(args.train_size // 5))

    tok = AutoTokenizer.from_pretrained(MODEL)
    encode = lambda batch: tok(batch["text"], truncation=True, max_length=256)
    train, test = train.map(encode, batched=True), test.map(encode, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=2, id2label={0: "NEGATIVE", 1: "POSITIVE"}, label2id={"NEGATIVE": 0, "POSITIVE": 1}
    )
    training_args = TrainingArguments(
        output_dir=args.out,
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=test,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    print(trainer.evaluate())
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)


if __name__ == "__main__":
    main()
