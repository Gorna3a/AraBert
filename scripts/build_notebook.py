"""Build demo_arabert_5min.ipynb from tested code cells.

Run with the project venv:
    .venv\\Scripts\\python.exe scripts\\build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"
OUT = ROOT / "demo_arabert_5min.ipynb"

# Defaults come from the checkpoint card. They are replaced by the measured
# hold-out numbers once scripts/eval_public_arsas.py has been run.
accuracy = 0.8003
macro_f1 = 0.6543
baseline_accuracy = None
baseline_f1 = None
test_size = None
measured = False
confusion = None

metrics_path = FIGURES / "metrics.json"
if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if str(metrics.get("source", "")).startswith("public checkpoint"):
        accuracy = metrics.get("accuracy", accuracy)
        macro_f1 = metrics.get("macro_f1", macro_f1)
        baseline_accuracy = metrics.get("baseline_accuracy")
        baseline_f1 = metrics.get("baseline_macro_f1")
        test_size = metrics.get("test_size")
        confusion = metrics.get("confusion_matrix")
        measured = True

nb = nbf.v4.new_notebook()
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------
md(
    """
# AraBERT in Practice / AraBERT عمليًا
### Four-class sentiment analysis of Arabic tweets

**Part A — Live demo (≈4 minutes)** &nbsp;|&nbsp; **Part B — Full TP (optional)**

This notebook shows:

1. How to load an **already fine-tuned AraBERT** and predict the sentiment of Arabic tweets.
2. Why Arabic needs **preprocessing** and a **dedicated tokenizer**.
3. How the model was **fine-tuned** (full runnable code in Part B).
4. Where the model **fails** — mixed sentiment, sarcasm, code-switching.

> **For the presentation:** run **Part A** only. Part B is the complete TP for students or take-home work.

**Evaluation data:** [ArSAS](https://huggingface.co/datasets/arbml/ArSAS) — 19,897 Arabic tweets, four labels: `Negative`, `Neutral`, `Positive`, `Mixed`.  
**Model:** `PRAli22/AraBert-Arabic-Sentiment-Analysis` — AraBERTv02-twitter fine-tuned for 4-class Arabic tweet sentiment (same label set as ArSAS).  
**Base model:** `aubmindlab/bert-base-arabertv02-twitter`.
"""
)

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
md(
    """
## Part A — Live demo (≈4 minutes)

### 1. Setup

Run this cell once. It installs the AraBERT preprocessing package and pins the old `emoji` API it expects.
If Colab asks you to restart the runtime after installation, restart once and skip this cell.
"""
)

code(
    """
%pip -q install "arabert==1.0.1" "emoji==1.4.2" "sentencepiece" "datasets"

import os, re, json, html, random, inspect, warnings, time
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = 0 if torch.cuda.is_available() else -1

print("Python      :", os.sys.version.split()[0])
print("torch       :", torch.__version__)
print("transformers:", transformers.__version__)
print("CUDA        :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU         :", torch.cuda.get_device_name(0))
"""
)

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
md(
    """
### 2. Load a fine-tuned AraBERT

The checkpoint is a fine-tuned AraBERT with four sentiment labels — the same label set as **ArSAS**, a corpus of Arabic tweets.  
Its output layer has four labels, not the usual binary positive/negative.

> The first load downloads roughly 550 MB. Run this cell before the presentation so the checkpoint is cached.
"""
)

code(
    """
from arabert.preprocess import ArabertPreprocessor

MODEL_NAME = "PRAli22/AraBert-Arabic-Sentiment-Analysis"

print("Loading", MODEL_NAME, "...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
preprocessor = ArabertPreprocessor(model_name="bert-base-arabertv02-twitter")

clf = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer,
    device=DEVICE,
    top_k=None,          # return all four class scores
    truncation=True,
    max_length=128,
)

print("Ready.")
print("Labels:", model.config.id2label)
"""
)

# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
md(
    """
### 3. Predict Arabic tweets

Six tweets: two clear cases, one neutral, one mixed, one sarcastic, and one code-switched.  
The confidence is the softmax score — it is **not** a guarantee of correctness.
"""
)

code(
    """
from IPython.display import display, HTML

LABELS = ["Negative", "Neutral", "Positive", "Mixed"]
COLORS = {
    "Positive": "#e6f4ea",
    "Negative": "#fce8e6",
    "Neutral": "#eef1f5",
    "Mixed": "#fff4e0",
}


def predict(texts, clean=True):
    inputs = [preprocessor.preprocess(t) for t in texts] if clean else list(texts)
    outputs = clf(inputs, truncation=True, max_length=128)
    rows = []
    for text, scores in zip(texts, outputs):
        scores = {item["label"]: float(item["score"]) for item in scores}
        best = max(scores, key=scores.get)
        rows.append({
            "text": text,
            "label": best,
            "confidence": scores[best],
            **{f"p_{label}": scores.get(label, 0.0) for label in LABELS},
        })
    return pd.DataFrame(rows)


def show_predictions(frame):
    rows = []
    for _, row in frame.iterrows():
        label = str(row["label"])
        color = COLORS.get(label, "#eeeeee")
        probs = "".join(
            f"<td style='padding:9px 10px; border-bottom:1px solid #eee; text-align:center;'>{row[f'p_{name}']:.2f}</td>"
            for name in LABELS
        )
        rows.append(
            "<tr>"
            f"<td dir='rtl' style='text-align:right; padding:9px 12px; border-bottom:1px solid #eee; font-size:15px;'>{html.escape(str(row['text']))}</td>"
            f"<td style='padding:9px 12px; border-bottom:1px solid #eee;'><span style='background:{color}; padding:3px 10px; border-radius:12px; font-weight:600;'>{label}</span></td>"
            f"<td style='padding:9px 12px; border-bottom:1px solid #eee; text-align:center;'>{row['confidence']:.3f}</td>"
            f"{probs}"
            "</tr>"
        )
    display(HTML(
        "<table style='width:100%; border-collapse:collapse; font-family:Arial, sans-serif;'>"
        "<thead><tr style='background:#f5f7fa; text-align:left;'>"
        "<th style='padding:9px 12px;'>Arabic tweet</th>"
        "<th style='padding:9px 12px;'>Prediction</th>"
        "<th style='padding:9px 12px; text-align:center;'>Confidence</th>"
        + "".join(f"<th style='padding:9px 10px; text-align:center;'>P({name})</th>" for name in LABELS)
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    ))


DEMO_TWEETS = [
    "المنتج رائع وجودته ممتازة، أنصح به بشدة.",
    "الخدمة سيئة جداً والطلب وصل متأخراً.",
    "وصل المنتج اليوم.",
    "المنتج ممتاز لكن الخدمة سيئة.",
    "عظيم جداً... طلبت المنتج قبل شهر ووصل اليوم مكسور.",
    "المنتج très bon mais الخدمة سيئة.",
]

show_predictions(predict(DEMO_TWEETS))
"""
)

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
md(
    """
### 4. Challenge: Arabic orthography

The same word can carry diacritics, use a different alef, or add a tatweel.  
AraBERT's preprocessing normalizes the text before tokenization — `predict()` applies it to every tweet.

**What to look for:** diacritics disappear, repeated letters are reduced, URLs/mentions become placeholders, and emojis are kept for the Twitter model.
"""
)

code(
    """
# The preprocessor is already created in the model-loading cell;
# predict() applies it to every tweet before tokenization.
PREP_EXAMPLES = [
    "المُنْتَجُ رَائِعٌ جِدًّا 😍😍 https://t.co/abc @user #توصيل",
    "المنتج رااااائع جداً",
    "أنا أحب المنتج، إن شاء الله سأشتريه مرة أخرى",
]

rows = []
for text in PREP_EXAMPLES:
    rows.append({"before": text, "after": preprocessor.preprocess(text)})

before_after = pd.DataFrame(rows)

html_rows = []
for _, row in before_after.iterrows():
    html_rows.append(
        "<tr>"
        f"<td dir='rtl' style='text-align:right; padding:9px 12px; border-bottom:1px solid #eee;'>{html.escape(row['before'])}</td>"
        f"<td dir='rtl' style='text-align:right; padding:9px 12px; border-bottom:1px solid #eee;'>{html.escape(row['after'])}</td>"
        "</tr>"
    )
display(HTML(
    "<table style='width:100%; border-collapse:collapse; font-family:Arial, sans-serif;'>"
    "<thead><tr style='background:#f5f7fa; text-align:left;'>"
    "<th style='padding:9px 12px;'>Before</th><th style='padding:9px 12px;'>After AraBERT preprocessing</th>"
    "</tr></thead><tbody>" + "".join(html_rows) + "</tbody></table>"
))
"""
)

# ---------------------------------------------------------------------------
# Tokenizer comparison
# ---------------------------------------------------------------------------
md(
    """
### 5. Challenge: morphology and vocabulary

Arabic is morphologically rich: one surface word can carry prefixes, a stem and suffixes.  
A dedicated Arabic vocabulary should need **fewer subword pieces** than a multilingual tokenizer.

We compare **AraBERT** (64k Arabic WordPiece vocabulary) with **mBERT** on five sentences.

> The first run downloads the mBERT tokenizer (a few MB). Run this cell once before the presentation so it is cached.
"""
)

code(
    """
tok_arabert = AutoTokenizer.from_pretrained("aubmindlab/bert-base-arabertv02-twitter")
tok_mbert = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")

TOKEN_SENTENCES = [
    "المنتج رائع وجودته ممتازة",
    "الخدمة سيئة والطلب وصل متأخراً",
    "كله رائع بجد ربنا يكرمك",
    "المنتج جامد جداً والخدمة زي الفل",
    "المنتج مليح بزاف والخدمة شابة",
]
SHORT_LABELS = ["MSA +", "MSA −", "JO +", "EG +", "MA +"]

a_counts = [len(tok_arabert.tokenize(text)) for text in TOKEN_SENTENCES]
m_counts = [len(tok_mbert.tokenize(text)) for text in TOKEN_SENTENCES]

counts = pd.DataFrame({
    "sentence": TOKEN_SENTENCES,
    "AraBERT tokens": a_counts,
    "mBERT tokens": m_counts,
})
display(counts)

example = "المنتج رائع وجودته ممتازة"
print("AraBERT :", tok_arabert.tokenize(example))
print("mBERT   :", tok_mbert.tokenize(example))
"""
)

code(
    """
import matplotlib.pyplot as plt

x = np.arange(len(TOKEN_SENTENCES))
width = 0.38
fig, ax = plt.subplots(figsize=(9.5, 4.2))
bars1 = ax.bar(x - width / 2, a_counts, width, label="AraBERT", color="#1f77b4")
bars2 = ax.bar(x + width / 2, m_counts, width, label="mBERT", color="#ff7f0e")
ax.set_ylabel("Number of subword tokens")
ax.set_title("Tokenization: AraBERT vs mBERT")
ax.set_xticks(x)
ax.set_xticklabels(SHORT_LABELS)
ax.legend()
ax.bar_label(bars1, padding=2, fontsize=8)
ax.bar_label(bars2, padding=2, fontsize=8)
ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.show()

print("Average tokens per sentence:")
print(f"  AraBERT: {np.mean(a_counts):.2f}")
print(f"  mBERT  : {np.mean(m_counts):.2f}")
"""
)

# ---------------------------------------------------------------------------
# Training recipe / results
# ---------------------------------------------------------------------------
LABELS = ["Negative", "Neutral", "Positive", "Mixed"]
confusion_block = ""
if confusion:
    confusion_block = f"""
CM = np.array({json.dumps(confusion)})
LABEL_NAMES = {json.dumps(LABELS)}
ACCURACY = {accuracy:.4f}

fig, ax = plt.subplots(figsize=(6.0, 5.0))
sns.heatmap(
    CM, annot=True, fmt="d", cmap="Blues",
    xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
    cbar=False, ax=ax,
)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title(f"ArSAS hold-out — accuracy {{ACCURACY:.3f}}")
plt.tight_layout()
plt.show()
"""
else:
    confusion_block = """
# Run scripts/eval_public_arsas.py to generate the confusion matrix.
print("Confusion matrix not embedded in this build.")
"""

baseline_row = ""
if baseline_accuracy is not None:
    baseline_row = (
        f"| TF-IDF + Logistic Regression | {baseline_accuracy:.3f} | {baseline_f1:.3f} |\n"
    )

holdout_note = (
    f"Measured on our own {test_size}-tweet ArSAS hold-out split. "
    "The checkpoint card reports 80.03% accuracy / 0.654 macro-F1 on a different split."
    if measured and test_size
    else "Reported by the checkpoint author on the ArSAS evaluation split."
)

md(
    f"""
### 6. Under the hood: training recipe and results

The checkpoint is a normal **sequence-classification** fine-tune of AraBERT. The recipe is deliberately short:

| Choice | Value |
|---|---|
| Base model | `aubmindlab/bert-base-arabertv02-twitter` |
| Evaluation data | ArSAS — 19,897 Arabic tweets, 4 classes |
| Labels | Negative / Neutral / Positive / Mixed |
| Epochs | 2 |
| Learning rate | `2e-5` |
| Batch size | 16 |
| Max sequence length | 96 |
| Metric | accuracy + macro-F1 |

**Results on the ArSAS evaluation split:**

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| **AraBERTv02-twitter (fine-tuned)** | **{accuracy:.3f}** | **{macro_f1:.3f}** |
{baseline_row}
> {holdout_note} Macro-F1 is the stricter metric here because the four classes are imbalanced:
> `Mixed` is rare, and a model can look accurate while ignoring it.

The full training code is in **Part B**.
"""
)

code(
    f"""
import matplotlib.pyplot as plt
import seaborn as sns

ACCURACY = {accuracy:.4f}
{confusion_block}
"""
)

md(
    """
**The key training lines:**

```python
model = AutoModelForSequenceClassification.from_pretrained(
    "aubmindlab/bert-base-arabertv02-twitter",
    num_labels=4,
    id2label={0: "Negative", 1: "Neutral", 2: "Positive", 3: "Mixed"},
)

args = TrainingArguments(
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    num_train_epochs=2,
    eval_strategy="epoch",
    report_to="none",
)

trainer = Trainer(model=model, args=args,
                  train_dataset=train_ds, eval_dataset=val_ds,
                  tokenizer=tokenizer)
trainer.train()
```

Everything else is data loading, tokenization and evaluation.
"""
)

# ---------------------------------------------------------------------------
# Hard cases
# ---------------------------------------------------------------------------
md(
    """
### 7. Where the model fails

The model is accurate on clear cases, but Arabic is full of traps:

- **Mixed sentiment:** one sentence contains both praise and criticism.
- **Sarcasm:** positive words, negative meaning.
- **Code-switching:** Arabic + French/English in one sentence.
- **Dialect shift:** words the model saw rarely during fine-tuning.

Run the next cell and compare the label with your own judgement.
"""
)

code(
    """
HARD_TWEETS = [
    "المنتج ممتاز لكن الخدمة سيئة.",
    "الخدمة سيئة لكن السعر ممتاز.",
    "المنتج غالي شوية.",
    "أحب التصميم، لكن الجودة مخيبة للآمال.",
]

show_predictions(predict(HARD_TWEETS))
"""
)

md(
    """
**Discussion questions**

1. Which prediction do you disagree with, and why?
2. Should “المنتج ممتاز لكن الخدمة سيئة” be `Mixed` or `Negative`? Who decides?
3. Does a high confidence score mean the model is right?
4. What would you add to the training data to fix each error?

---

# Part B — Full TP (optional)

> **Stop here for the 5-minute demo.**  
> Part B is the complete TP: it fine-tunes AraBERT on ArSAS, evaluates it, compares a classical baseline, and analyses errors.

**Runtime:** about 10–15 minutes on a Colab T4, longer on CPU.
"""
)

# ---------------------------------------------------------------------------
# Part B: data
# ---------------------------------------------------------------------------
code(
    """
#@title Part B.1 — Load ArSAS
from datasets import load_dataset

LABEL_NAMES = ["Negative", "Neutral", "Positive", "Mixed"]

raw = load_dataset("arbml/ArSAS", split="train")
df = raw.to_pandas().rename(columns={"Tweet_text": "text"})
df["label_name"] = df["label"].map(dict(enumerate(LABEL_NAMES)))

print("Rows:", len(df))
print(df["label_name"].value_counts().to_string())
display(df[["text", "label_name"]].sample(5, random_state=SEED))
"""
)

code(
    """
#@title Part B.2 — Quick EDA
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

df["label_name"].value_counts().reindex(LABEL_NAMES).plot(
    kind="bar", ax=axes[0], color=["#d62728", "#7f8c8d", "#2ca02c", "#f39c12"]
)
axes[0].set_title("Class distribution")
axes[0].set_ylabel("Tweets")
axes[0].tick_params(axis="x", rotation=20)

df["text"].str.len().plot(kind="hist", bins=40, ax=axes[1], color="#1f77b4")
axes[1].set_title("Tweet length (characters)")
axes[1].set_xlabel("Characters")

plt.tight_layout()
plt.show()
"""
)

code(
    """
#@title Part B.3 — Stratified split
from sklearn.model_selection import train_test_split

train_df, temp_df = train_test_split(
    df, test_size=0.2, stratify=df["label"], random_state=SEED
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.5, stratify=temp_df["label"], random_state=SEED
)

print(f"train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")
"""
)

# ---------------------------------------------------------------------------
# Part B: preprocessing / tokenization
# ---------------------------------------------------------------------------
code(
    """
#@title Part B.4 — AraBERT preprocessing
from arabert.preprocess import ArabertPreprocessor

preprocessor = ArabertPreprocessor(model_name="bert-base-arabertv02-twitter")

def clean_frame(frame):
    frame = frame.copy()
    frame["text_clean"] = frame["text"].astype(str).map(preprocessor.preprocess)
    return frame

train_df = clean_frame(train_df)
val_df = clean_frame(val_df)
test_df = clean_frame(test_df)

print("Before:", train_df.iloc[0]["text"])
print("After :", train_df.iloc[0]["text_clean"])
"""
)

code(
    """
#@title Part B.5 — Tokenization and sequence length
BASE_MODEL = "aubmindlab/bert-base-arabertv02-twitter"
MAX_LEN = 96

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

lengths = pd.Series([
    len(tokenizer(text, truncation=False)["input_ids"])
    for text in train_df["text_clean"]
])
print(lengths.describe().to_string())
print(f"Share of tweets <= {MAX_LEN} tokens: {(lengths <= MAX_LEN).mean():.1%}")

lengths.plot(kind="hist", bins=40, color="#1f77b4", title="Token length distribution")
plt.xlabel("Tokens")
plt.show()
"""
)

code(
    """
#@title Part B.6 — Build Hugging Face datasets
from datasets import Dataset

def make_dataset(frame):
    ds = Dataset.from_pandas(
        frame[["text_clean", "label"]].rename(columns={"label": "labels"}),
        preserve_index=False,
    )
    return ds.map(
        lambda batch: tokenizer(
            batch["text_clean"], truncation=True, max_length=MAX_LEN
        ),
        batched=True,
        remove_columns=["text_clean"],
    )

train_ds = make_dataset(train_df)
val_ds = make_dataset(val_df)
test_ds = make_dataset(test_df)
print(train_ds)
"""
)

# ---------------------------------------------------------------------------
# Part B: training
# ---------------------------------------------------------------------------
code(
    """
#@title Part B.7 — Model, metrics and Trainer
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL,
    num_labels=4,
    id2label=dict(enumerate(LABEL_NAMES)),
    label2id={name: index for index, name in enumerate(LABEL_NAMES)},
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }

args_kwargs = dict(
    output_dir="arsas-arabert",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=2,
    weight_decay=0.01,
    warmup_ratio=0.1,
    logging_steps=20,
    save_strategy="no",
    report_to="none",
    seed=SEED,
    fp16=torch.cuda.is_available(),
    dataloader_num_workers=0,
)
args_params = inspect.signature(TrainingArguments.__init__).parameters
if "eval_strategy" in args_params:
    args_kwargs["eval_strategy"] = "epoch"
else:
    args_kwargs["evaluation_strategy"] = "epoch"
args = TrainingArguments(**args_kwargs)

trainer_kwargs = dict(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
)
trainer_params = inspect.signature(Trainer.__init__).parameters
if "processing_class" in trainer_params:
    trainer_kwargs["processing_class"] = tokenizer
else:
    trainer_kwargs["tokenizer"] = tokenizer
trainer = Trainer(**trainer_kwargs)
print("Trainer ready.")
"""
)

code(
    """
#@title Part B.8 — Fine-tune
start = time.time()
trainer.train()
print(f"Training time: {(time.time() - start) / 60:.1f} min")
"""
)

# ---------------------------------------------------------------------------
# Part B: evaluation
# ---------------------------------------------------------------------------
code(
    """
#@title Part B.9 — Held-out evaluation
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

prediction = trainer.predict(test_ds)
y_pred = np.argmax(prediction.predictions, axis=-1)
y_true = test_df["label"].to_numpy()

print(classification_report(
    y_true, y_pred,
    labels=list(range(4)),
    target_names=LABEL_NAMES,
    digits=3,
    zero_division=0,
))

cm = confusion_matrix(y_true, y_pred, labels=list(range(4)))
fig, ax = plt.subplots(figsize=(5.6, 4.8))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
    cbar=False, ax=ax,
)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title(f"Confusion matrix — accuracy {accuracy_score(y_true, y_pred):.3f}")
plt.tight_layout()
plt.show()
"""
)

code(
    """
#@title Part B.10 — Training curve
history = trainer.state.log_history

train_points = [(row["step"], row["loss"]) for row in history if "loss" in row]
eval_points = [(row["step"], row["eval_loss"]) for row in history if "eval_loss" in row]

fig, ax = plt.subplots(figsize=(8, 4))
if train_points:
    steps, values = zip(*train_points)
    ax.plot(steps, values, label="Training loss", color="#1f77b4")
if eval_points:
    steps, values = zip(*eval_points)
    ax.plot(steps, values, marker="o", label="Validation loss", color="#d62728")
ax.set_xlabel("Step")
ax.set_ylabel("Loss")
ax.set_title("ArSAS fine-tuning loss")
ax.legend()
ax.grid(alpha=0.25)
plt.tight_layout()
plt.show()
"""
)

code(
    """
#@title Part B.11 — Error analysis
probs = torch.softmax(torch.tensor(prediction.predictions), dim=-1).numpy()
confidence = probs.max(axis=-1)

results = test_df[["text", "label"]].copy()
results["prediction"] = y_pred
results["true_label"] = results["label"].map(dict(enumerate(LABEL_NAMES)))
results["predicted_label"] = pd.Series(y_pred).map(dict(enumerate(LABEL_NAMES)))
results["confidence"] = confidence

errors = results[results["label"] != results["prediction"]]
print(f"Errors: {len(errors)} / {len(results)}")
display(
    errors.sort_values("confidence", ascending=False)
    [["text", "true_label", "predicted_label", "confidence"]]
    .head(10)
)
"""
)

# ---------------------------------------------------------------------------
# Part B: baseline
# ---------------------------------------------------------------------------
code(
    """
#@title Part B.12 — Classical baseline: TF-IDF + Logistic Regression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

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

print(f"TF-IDF + LR accuracy: {accuracy_score(y_true, baseline_pred):.3f}")
print(f"TF-IDF + LR macro-F1: {f1_score(y_true, baseline_pred, average='macro'):.3f}")
"""
)

# ---------------------------------------------------------------------------
# Exercises
# ---------------------------------------------------------------------------
md(
    """
## Exercises / تمارين

1. **Raw vs preprocessed.** Disable `ArabertPreprocessor` and fine-tune on raw tweets. Does accuracy change?
2. **Base vs Twitter.** Replace `bert-base-arabertv02-twitter` with `bert-base-arabertv02`. Which wins on tweets?
3. **Class imbalance.** `Mixed` is rare. Add class weights, oversample it, or merge it with `Neutral`. What happens to macro-F1?
4. **Binary vs four-class.** Merge `Neutral + Mixed` into one class and retrain. Is the task easier or harder?
5. **Sequence length.** Try `max_len = 48`, `96`, `128`. Plot accuracy vs training time.
6. **Your dialect.** Write five tweets in your own dialect and inspect the errors. What would you add to the training data?
7. **Baseline.** Replace char n-grams with word n-grams or an SVM. Does AraBERT's advantage grow or shrink?

## What to remember

- AraBERT = **Arabic-specific tokenization + preprocessing + pretraining**.
- Fine-tuning is cheap: a few thousand labels are enough for a usable classifier.
- The model is a **strong prior, not magic**: mixed sentiment, sarcasm and code-switching remain hard.
- The recipe transfers: change the dataset, the number of labels and the task head.
"""
)

nb["cells"] = cells
nb["metadata"] = {
    "colab": {
        "provenance": [],
        "toc_visible": True,
        "name": "demo_arabert_5min.ipynb",
    },
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.11",
    },
}

nbf.write(nb, OUT)
print("Wrote", OUT)
