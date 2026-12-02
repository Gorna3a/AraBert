"""Print the exact demo predictions, raw vs preprocessed, for the cheat sheet."""

import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from arabert.preprocess import ArabertPreprocessor

MODEL = "PRAli22/AraBert-Arabic-Sentiment-Analysis"

DEMO = [
    "المنتج رائع وجودته ممتازة، أنصح به بشدة.",
    "الخدمة سيئة جداً والطلب وصل متأخراً.",
    "وصل المنتج اليوم.",
    "المنتج ممتاز لكن الخدمة سيئة.",
    "عظيم جداً... طلبت المنتج قبل شهر ووصل اليوم مكسور.",
    "المنتج très bon mais الخدمة سيئة.",
    "الخدمة سيئة لكن السعر ممتاز.",
    "المنتج غالي شوية.",
    "أحب التصميم، لكن الجودة مخيبة للآمال.",
    "ما شاء الله، المنتج وصل بسرعة والجودة ممتازة.",
]

prep = ArabertPreprocessor("bert-base-arabertv02-twitter")
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL)
model.eval()


def run(texts):
    enc = tokenizer(
        texts, truncation=True, max_length=128, padding=True, return_tensors="pt"
    )
    with torch.no_grad():
        logits = model(**enc).logits
    probs = torch.softmax(logits, dim=-1)
    rows = []
    for prob in probs:
        index = int(prob.argmax())
        rows.append(
            (
                model.config.id2label[index],
                float(prob[index]),
                {model.config.id2label[i]: float(prob[i]) for i in range(4)},
            )
        )
    return rows


cleaned = [prep.preprocess(text) for text in DEMO]
raw_rows = run(DEMO)
clean_rows = run(cleaned)

for text, clean, raw_row, clean_row in zip(DEMO, cleaned, raw_rows, clean_rows):
    print("\n" + text)
    print("  clean:", clean)
    for name, (label, conf, probs) in [("raw  ", raw_row), ("clean", clean_row)]:
        detail = " ".join(f"{k}={v:.2f}" for k, v in probs.items())
        print(f"  {name}: {label:>8s} {conf:.3f} | {detail}")
