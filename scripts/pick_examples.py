"""Pick short, presentation-friendly examples from the hold-out evaluation."""

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
detail = json.loads((ROOT / "figures" / "eval_details.json").read_text(encoding="utf-8"))

LABELS = ["Negative", "Neutral", "Positive", "Mixed"]
rows = []
for text, true, pred, conf in zip(
    detail["text"], detail["true"], detail["pred"], detail["confidence"]
):
    rows.append(
        {
            "text": text,
            "true": LABELS[true],
            "pred": LABELS[pred],
            "conf": float(conf),
            "length": len(text),
        }
    )


def show(title, items):
    print("\n" + "=" * 90)
    print(title, f"({len(items)})")
    print("=" * 90)
    for row in items[:12]:
        print(
            f"{row['conf']:.3f} | true={row['true']:>8s} pred={row['pred']:>8s} | "
            f"{row['text'][:160]}"
        )


mixed = [row for row in rows if row["true"] == "Mixed" and len(row["text"]) <= 140]
show(
    "Mixed -> Mixed (short)",
    sorted([row for row in mixed if row["pred"] == "Mixed"], key=lambda r: -r["conf"]),
)
show(
    "Mixed -> other (short)",
    sorted([row for row in mixed if row["pred"] != "Mixed"], key=lambda r: -r["conf"]),
)
show(
    "High-confidence errors (short)",
    sorted(
        [row for row in rows if row["true"] != row["pred"] and len(row["text"]) <= 120],
        key=lambda r: -r["conf"],
    ),
)
