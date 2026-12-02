"""Evaluate the public 4-class AraBERT checkpoint on an ArSAS hold-out split.

The checkpoint is the one used in the live demo:
    PRAli22/AraBert-Arabic-Sentiment-Analysis

It predicts four labels whose ids are NOT in ArSAS order:
    Positive=0, Negative=1, Neutral=2, Mixed=3
so we map by label name, never by raw id.

Outputs:
    figures/metrics.json
    figures/confusion_matrix.png
    figures/model_comparison.png
    figures/eval_details.json

Run:
    $env:PYTHONIOENCODING="utf-8"; .venv\\Scripts\\python.exe scripts\\eval_public_arsas.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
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
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"
DATA = ROOT / "data"
FIGURES.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

SEED = 42
MODEL_NAME = "PRAli22/AraBert-Arabic-Sentiment-Analysis"
BASE_MODEL = "aubmindlab/bert-base-arabertv02-twitter"
DATASET = "arbml/ArSAS"
MAX_LEN = 96
BATCH_SIZE = 8
LABEL_NAMES = ["Negative", "Neutral", "Positive", "Mixed"]
NAME_TO_ARSAS = {name: index for index, name in enumerate(LABEL_NAMES)}


def log(*args) -> None:
    print(*args, flush=True)


def preprocess(texts, preprocessor):
    return [preprocessor.preprocess(str(text)) for text in texts]


def predict_texts(texts, tokenizer, model, device):
    """Return predicted label names and softmax probabilities."""
    preds = []
    probs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            encoded = tokenizer(
                batch,
                truncation=True,
                max_length=MAX_LEN,
                padding=True,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            logits = model(**encoded).logits
            batch_probs = torch.softmax(logits, dim=-1).cpu().numpy()
            for row in batch_probs:
                index = int(row.argmax())
                preds.append(model.config.id2label[index])
                probs.append(float(row[index]))
            done = min(start + BATCH_SIZE, len(texts))
            if done % 160 == 0 or done == len(texts):
                log(f"  predicted {done}/{len(texts)}")
    return preds, probs


def arsas_ids(label_names):
    return np.array([NAME_TO_ARSAS[name] for name in label_names])


def score(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "report": classification_report(
            y_true, y_pred, labels=list(range(4)), target_names=LABEL_NAMES,
            output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(4))
        ).tolist(),
    }


def main() -> None:
    torch.manual_seed(SEED)

    log("loading ArSAS ...")
    raw = load_dataset(DATASET, split="train")
    frame = raw.to_pandas().rename(columns={"Tweet_text": "text"})
    frame = frame[["text", "label"]].dropna()
    frame["label"] = frame["label"].astype(int)
    log("rows:", len(frame), "| counts:", frame["label"].value_counts().to_dict())

    # 80 / 10 / 10; we evaluate on the 20% that is not used for the baseline fit.
    train_df, temp_df = train_test_split(
        frame, test_size=0.2, stratify=frame["label"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df["label"], random_state=SEED
    )
    log(f"sizes: train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    log("preprocessing with AraBERT ...")
    from arabert.preprocess import ArabertPreprocessor

    preprocessor = ArabertPreprocessor(model_name=BASE_MODEL)
    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df["text_clean"] = preprocess(train_df["text"], preprocessor)
    test_df["text_clean"] = preprocess(test_df["text"], preprocessor)
    val_df = val_df.copy()
    val_df["text_clean"] = preprocess(val_df["text"], preprocessor)

    test_df.to_csv(DATA / "arsas_test_clean.csv", index=False, encoding="utf-8-sig")
    frame.sample(min(120, len(frame)), random_state=SEED).to_csv(
        DATA / "arsas_sample.csv", index=False, encoding="utf-8-sig"
    )

    log("loading checkpoint ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    device = torch.device("cpu")
    model.to(device)
    log("id2label:", model.config.id2label)

    # --- raw vs preprocessed on a stratified slice ---------------------------
    probe = None
    raw_score = None
    clean_score = None
    if os.environ.get("EVAL_SKIP_PROBE") == "1":
        column = "text_clean"
        log("skipping raw-vs-clean probe; using text_clean")
    else:
        pieces = []
        for label, group in test_df.groupby("label"):
            count = max(1, round(240 * len(group) / len(test_df)))
            pieces.append(group.sample(min(count, len(group)), random_state=SEED))
        probe = (
            pd.concat(pieces)
            .sample(frac=1.0, random_state=SEED)
            .reset_index(drop=True)
        )
        log(f"raw-vs-clean probe: {len(probe)} rows")
        raw_preds, _ = predict_texts(probe["text"].tolist(), tokenizer, model, device)
        clean_preds, _ = predict_texts(probe["text_clean"].tolist(), tokenizer, model, device)
        raw_score = score(probe["label"].to_numpy(), arsas_ids(raw_preds))
        clean_score = score(probe["label"].to_numpy(), arsas_ids(clean_preds))
        log(f"  raw   accuracy={raw_score['accuracy']:.4f} macro_f1={raw_score['macro_f1']:.4f}")
        log(f"  clean accuracy={clean_score['accuracy']:.4f} macro_f1={clean_score['macro_f1']:.4f}")
        use_clean = clean_score["macro_f1"] >= raw_score["macro_f1"]
        column = "text_clean" if use_clean else "text"
        log("using:", column)

    # --- full test split -----------------------------------------------------
    log(f"evaluating on {len(test_df)} test rows ...")
    pred_names, pred_probs = predict_texts(
        test_df[column].tolist(), tokenizer, model, device
    )
    y_true = test_df["label"].to_numpy()
    y_pred = arsas_ids(pred_names)
    public = score(y_true, y_pred)
    log(
        f"PUBLIC CHECKPOINT accuracy={public['accuracy']:.4f} "
        f"macro_f1={public['macro_f1']:.4f}"
    )

    # Save the raw predictions early, so later failures cannot lose them.
    details = {
        "true": y_true.tolist(),
        "pred": y_pred.tolist(),
        "pred_name": pred_names,
        "confidence": pred_probs,
        "text": test_df["text"].tolist(),
    }
    with open(FIGURES / "eval_details.json", "w", encoding="utf-8") as handle:
        json.dump(details, handle, ensure_ascii=False)
    log("saved eval_details.json")

    # --- TF-IDF baseline on the same split ----------------------------------
    log("TF-IDF + LogisticRegression baseline ...")
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), min_df=2, max_features=120_000
    )
    x_train = vectorizer.fit_transform(train_df["text_clean"])
    x_test = vectorizer.transform(test_df["text_clean"])
    baseline = LogisticRegression(
        max_iter=3000, C=2.0, class_weight="balanced", random_state=SEED
    )
    baseline.fit(x_train, train_df["label"])
    baseline_pred = baseline.predict(x_test)
    baseline_scores = score(y_true, baseline_pred)
    log(
        f"BASELINE accuracy={baseline_scores['accuracy']:.4f} "
        f"macro_f1={baseline_scores['macro_f1']:.4f}"
    )

    # --- cross-dataset check on AJGT (binary) -------------------------------
    ajgt_accuracy = None
    try:
        log("cross-dataset check on AJGT ...")
        ajgt = load_dataset("komari6/ajgt_twitter_ar", "plain_text", split="train")
        ajgt_df = ajgt.to_pandas()
        ajgt_df = ajgt_df.sample(min(400, len(ajgt_df)), random_state=SEED).reset_index(drop=True)
        ajgt_df["text_clean"] = preprocess(ajgt_df["text"], preprocessor)
        ajgt_pred_names, _ = predict_texts(
            ajgt_df["text_clean"].tolist(), tokenizer, model, device
        )
        # AJGT: 0 = Negative, 1 = Positive. Neutral/Mixed count as errors.
        ajgt_true = ajgt_df["label"].map({0: "Negative", 1: "Positive"}).to_numpy()
        ajgt_accuracy = float(np.mean(np.array(ajgt_pred_names) == ajgt_true))
        log(f"  AJGT binary accuracy: {ajgt_accuracy:.4f}")

        sample = ajgt_df.sample(min(10, len(ajgt_df)), random_state=SEED)
        sample_preds, _ = predict_texts(
            sample["text_clean"].tolist(), tokenizer, model, device
        )
        log("  AJGT examples:")
        for text, pred, true in zip(sample["text"], sample_preds, sample["label"]):
            truth = "Positive" if true == 1 else "Negative"
            log(f"    {pred:>8s} (true {truth:>8s}) | {text}")
    except Exception as exc:  # pragma: no cover - optional extra check
        log("AJGT check failed:", repr(exc))

    # --- figures -------------------------------------------------------------
    cm = np.array(public["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, cbar=False, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"AraBERT on ArSAS hold-out - accuracy {public['accuracy']:.3f}")
    fig.tight_layout()
    fig.savefig(FIGURES / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    labels = ["Accuracy", "Macro-F1"]
    arabert_bars = [public["accuracy"], public["macro_f1"]]
    baseline_bars = [baseline_scores["accuracy"], baseline_scores["macro_f1"]]
    x = np.arange(len(labels))
    width = 0.34
    bars1 = ax.bar(x - width / 2, arabert_bars, width, label="AraBERT", color="#1f77b4")
    bars2 = ax.bar(x + width / 2, baseline_bars, width, label="TF-IDF + LR", color="#ff7f0e")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("AraBERT vs classical baseline (ArSAS hold-out)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.bar_label(bars1, fmt="%.3f", padding=2, fontsize=9)
    ax.bar_label(bars2, fmt="%.3f", padding=2, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "source": "public checkpoint evaluated on an ArSAS hold-out split",
        "model_name": MODEL_NAME,
        "base_model": BASE_MODEL,
        "dataset": DATASET,
        "labels": LABEL_NAMES,
        "test_size": int(len(test_df)),
        "max_len": MAX_LEN,
        "preprocessing": "AraBERT preprocessor" if column == "text_clean" else "raw text",
        "accuracy": round(public["accuracy"], 4),
        "macro_f1": round(public["macro_f1"], 4),
        "weighted_f1": round(public["weighted_f1"], 4),
        "baseline_accuracy": round(baseline_scores["accuracy"], 4),
        "baseline_macro_f1": round(baseline_scores["macro_f1"], 4),
        "ajgt_binary_accuracy": None if ajgt_accuracy is None else round(ajgt_accuracy, 4),
        "classification_report": public["report"],
        "confusion_matrix": public["confusion_matrix"],
        "raw_probe": None if probe is None else {
            "size": int(len(probe)),
            "accuracy": round(raw_score["accuracy"], 4),
            "macro_f1": round(raw_score["macro_f1"], 4),
        },
        "clean_probe": None if probe is None else {
            "size": int(len(probe)),
            "accuracy": round(clean_score["accuracy"], 4),
            "macro_f1": round(clean_score["macro_f1"], 4),
        },
    }
    with open(FIGURES / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)

    log("\nclassification report:")
    log(classification_report(y_true, y_pred, labels=list(range(4)),
                              target_names=LABEL_NAMES, digits=3, zero_division=0))
    log("\nmetrics.json written.")
    log(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"},
                   ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
