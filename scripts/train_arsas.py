"""Fine-tune AraBERT on ArSAS (4-class Arabic tweet sentiment).

This is an optional local experiment. It writes `*_local` figures and
`metrics_local.json`, so it does not overwrite the public-checkpoint evaluation
used in the slides.

Usage:
    .venv\\Scripts\\python.exe scripts\\train_arsas.py

Environment variables:
    ARSAS_SAMPLE_SIZE=0   train on the full 19,897 tweets
    ARSAS_EPOCHS=2        number of epochs
"""

from __future__ import annotations

import inspect
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"
DATA = ROOT / "data"
MODELS = ROOT / "models"
for path in (FIGURES, DATA, MODELS):
    path.mkdir(parents=True, exist_ok=True)

SEED = 42
BASE_MODEL = "aubmindlab/bert-base-arabertv02-twitter"
DATASET = "arbml/ArSAS"
MAX_LEN = 96
EPOCHS = int(os.environ.get("ARSAS_EPOCHS", "2"))
BATCH_SIZE = 16
LR = 2e-5
SAMPLE_SIZE = int(os.environ.get("ARSAS_SAMPLE_SIZE", "6000"))  # 0 -> full dataset
LABEL_NAMES = ["Negative", "Neutral", "Positive", "Mixed"]


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_preprocessor():
    from arabert.preprocess import ArabertPreprocessor

    return ArabertPreprocessor(model_name=BASE_MODEL)


def build_training_args(output_dir: Path) -> TrainingArguments:
    kwargs = dict(
        output_dir=str(output_dir),
        learning_rate=LR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=32,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_steps=25,
        save_strategy="no",
        report_to="none",
        seed=SEED,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
    )
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"
    return TrainingArguments(**kwargs)


def tokenize_dataset(ds, tokenizer):
    def encode(batch):
        return tokenizer(batch["text_clean"], truncation=True, max_length=MAX_LEN)

    return ds.map(encode, batched=True, remove_columns=["text_clean"])


def plot_tokenizer_comparison() -> None:
    sentences = [
        "المنتج رائع وجودته ممتازة",
        "الخدمة سيئة والطلب وصل متأخراً",
        "كله رائع بجد ربنا يكرمك",
        "المنتج جامد جداً والخدمة زي الفل",
        "المنتج مليح بزاف والخدمة شابة",
        "عظيم جداً... وصل اليوم مكسور",
    ]
    tok_arabert = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok_mbert = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
    a_counts = [len(tok_arabert.tokenize(s)) for s in sentences]
    m_counts = [len(tok_mbert.tokenize(s)) for s in sentences]

    x = np.arange(len(sentences))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars1 = ax.bar(x - width / 2, a_counts, width, label="AraBERT", color="#1f77b4")
    bars2 = ax.bar(x + width / 2, m_counts, width, label="mBERT", color="#ff7f0e")
    ax.set_ylabel("Number of subword tokens")
    ax.set_title("Tokenization: AraBERT vs mBERT")
    ax.set_xticks(x)
    ax.set_xticklabels([f"S{i + 1}" for i in range(len(sentences))])
    ax.legend()
    ax.bar_label(bars1, padding=2, fontsize=8)
    ax.bar_label(bars2, padding=2, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "tokenizer_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    with open(FIGURES / "tokenizer_counts.json", "w", encoding="utf-8") as handle:
        json.dump(
            {"sentences": sentences, "arabert": a_counts, "mbert": m_counts},
            handle,
            ensure_ascii=False,
            indent=2,
        )


def plot_pipeline_diagram() -> None:
    fig, ax = plt.subplots(figsize=(13, 2.8))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 2.8)
    ax.axis("off")
    steps = [
        ("Arabic tweet", "#e8f1fb"),
        ("Preprocess", "#dce9f7"),
        ("Tokenize", "#d0e1f3"),
        ("AraBERT\nencoder", "#b9d4ee"),
        ("[CLS]\nvector", "#a5c8e9"),
        ("Classifier", "#8fbbe4"),
        ("Negative /\nNeutral /\nPositive / Mixed", "#f6c85f"),
    ]
    width = 1.55
    gap = 0.22
    x = 0.25
    for index, (label, color) in enumerate(steps):
        ax.add_patch(
            plt.Rectangle(
                (x, 0.8), width, 1.15, facecolor=color, edgecolor="#2f4b63", lw=1.2
            )
        )
        ax.text(
            x + width / 2,
            1.375,
            label,
            ha="center",
            va="center",
            fontsize=10.5,
            weight="bold" if index in (3, 6) else "normal",
            color="#12263a",
        )
        if index < len(steps) - 1:
            ax.annotate(
                "",
                xy=(x + width + gap - 0.02, 1.375),
                xytext=(x + width + 0.02, 1.375),
                arrowprops=dict(arrowstyle="->", lw=1.4, color="#2f4b63"),
            )
        x += width + gap
    ax.text(
        6.5,
        0.35,
        "Raw Arabic text  →  normalization  →  subwords  →  contextual representation  →  label",
        ha="center",
        fontsize=10.5,
        color="#44576b",
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_seed()
    print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
    print("loading ArSAS...")
    raw = load_dataset(DATASET, split="train")
    frame = raw.to_pandas().rename(columns={"Tweet_text": "text"})
    frame = frame[["text", "label"]].dropna()
    frame["label"] = frame["label"].astype(int)
    if SAMPLE_SIZE and SAMPLE_SIZE < len(frame):
        pieces = []
        for _, group in frame.groupby("label"):
            count = max(1, int(round(SAMPLE_SIZE * len(group) / len(frame))))
            pieces.append(group.sample(min(count, len(group)), random_state=SEED))
        frame = (
            pd.concat(pieces)
            .sample(frac=1.0, random_state=SEED)
            .reset_index(drop=True)
        )
    print("rows:", len(frame))
    print(frame["label"].map(dict(enumerate(LABEL_NAMES))).value_counts().to_dict())

    train_df, temp_df = train_test_split(
        frame, test_size=0.2, stratify=frame["label"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df["label"], random_state=SEED
    )
    print(f"sizes: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    print("preprocessing with AraBERT...")
    preprocessor = make_preprocessor()

    def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["text_clean"] = [preprocessor.preprocess(str(text)) for text in df["text"]]
        return df

    train_df = clean_frame(train_df)
    val_df = clean_frame(val_df)
    test_df = clean_frame(test_df)

    train_df.to_csv(DATA / "arsas_train_clean.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(DATA / "arsas_test_clean.csv", index=False, encoding="utf-8-sig")
    frame.sample(min(120, len(frame)), random_state=SEED).to_csv(
        DATA / "arsas_sample.csv", index=False, encoding="utf-8-sig"
    )

    from datasets import Dataset

    def make_dataset(df):
        ds = Dataset.from_pandas(
            df[["text_clean", "label"]].rename(columns={"label": "labels"}),
            preserve_index=False,
        )
        return tokenize_dataset(ds, tokenizer)

    print("loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=4,
        id2label=dict(enumerate(LABEL_NAMES)),
        label2id={name: index for index, name in enumerate(LABEL_NAMES)},
    )

    train_tok = make_dataset(train_df)
    val_tok = make_dataset(val_df)
    test_tok = make_dataset(test_df)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro"),
        }

    args = build_training_args(MODELS / "arsas_arabert")
    trainer_kwargs = dict(
        model=model,
        args=args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)

    started = time.time()
    print("training...")
    trainer.train()
    train_time = time.time() - started
    print(f"training time: {train_time / 60:.1f} min")

    print("evaluating...")
    predictions = trainer.predict(test_tok)
    y_pred = np.argmax(predictions.predictions, axis=-1)
    y_true = test_df["label"].to_numpy()

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    report = classification_report(
        y_true, y_pred, target_names=LABEL_NAMES, output_dict=True
    )
    print(classification_report(y_true, y_pred, target_names=LABEL_NAMES, digits=3))

    history = trainer.state.log_history
    train_steps = [row["step"] for row in history if "loss" in row]
    train_loss = [row["loss"] for row in history if "loss" in row]
    eval_steps = [row["step"] for row in history if "eval_loss" in row]
    eval_loss = [row["eval_loss"] for row in history if "eval_loss" in row]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(train_steps, train_loss, label="Training loss", color="#1f77b4")
    if eval_steps:
        ax.plot(eval_steps, eval_loss, marker="o", label="Validation loss", color="#d62728")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("ArSAS fine-tuning loss")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "training_curve_local.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(4)))
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix — accuracy {acc:.3f}")
    fig.tight_layout()
    fig.savefig(FIGURES / "confusion_matrix_local.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("TF-IDF baseline...")
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), min_df=2, max_features=80_000
    )
    x_train = vectorizer.fit_transform(train_df["text_clean"])
    x_test = vectorizer.transform(test_df["text_clean"])
    baseline = LogisticRegression(
        max_iter=3000, C=2.0, class_weight="balanced", random_state=SEED
    )
    baseline.fit(x_train, train_df["label"])
    baseline_pred = baseline.predict(x_test)
    baseline_acc = accuracy_score(y_true, baseline_pred)
    baseline_f1 = f1_score(y_true, baseline_pred, average="macro")

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    labels = ["Accuracy", "Macro-F1"]
    arabert_scores = [acc, macro_f1]
    baseline_scores = [baseline_acc, baseline_f1]
    x = np.arange(len(labels))
    width = 0.34
    b1 = ax.bar(x - width / 2, arabert_scores, width, label="AraBERT", color="#1f77b4")
    b2 = ax.bar(x + width / 2, baseline_scores, width, label="TF-IDF + LR", color="#ff7f0e")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("AraBERT vs classical baseline (ArSAS)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.bar_label(b1, fmt="%.3f", padding=2, fontsize=9)
    ax.bar_label(b2, fmt="%.3f", padding=2, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "model_comparison_local.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "base_model": BASE_MODEL,
        "dataset": DATASET,
        "sample_size": SAMPLE_SIZE or None,
        "train_size": int(len(train_df)),
        "val_size": int(len(val_df)),
        "test_size": int(len(test_df)),
        "epochs": EPOCHS,
        "max_len": MAX_LEN,
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "train_time_sec": round(train_time, 1),
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "baseline_accuracy": round(float(baseline_acc), 4),
        "baseline_macro_f1": round(float(baseline_f1), 4),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "label_names": LABEL_NAMES,
    }
    with open(FIGURES / "metrics_local.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    plot_tokenizer_comparison()
    plot_pipeline_diagram()
    print("done. figures saved to", FIGURES)


if __name__ == "__main__":
    main()
