"""Interactive Gradio interface to try the fine-tuned AraBERT sentiment model.

Run locally:
    .venv\\Scripts\\python.exe app_arabert.py
    -> http://127.0.0.1:7860

Or on Colab:
    %pip install -q gradio
    from app_arabert import demo
    demo.launch(share=True)

The interface uses the public fine-tuned checkpoint:
    PRAli22/AraBert-Arabic-Sentiment-Analysis
(AraBERTv02 fine-tuned for 4-class sentiment: Negative / Neutral / Positive / Mixed).
"""

import gradio as gr
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "PRAli22/AraBert-Arabic-Sentiment-Analysis"


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


class AraBERTService:
    def __init__(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.preprocessor = None
        # Use the checkpoint's own label order (id -> label name) for inference.
        self.labels = [self.model.config.id2label[i] for i in sorted(self.model.config.id2label)]

    def _clean(self, text: str) -> str:
        if self.preprocessor is None:
            from arabert.preprocess import ArabertPreprocessor

            self.preprocessor = ArabertPreprocessor(model_name="bert-base-arabertv02-twitter")
        return self.preprocessor.preprocess(text)

    def predict(self, text: str, clean: bool = True):
        text = (text or "").strip()
        if not text:
            return "", "Empty input", []

        inputs = self.tokenizer(
            [text], padding=True, truncation=True, max_length=128, return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            raw_logits = self.model(**inputs).logits[0].cpu().numpy()
        raw_probs = _softmax(raw_logits)

        cleaned = None
        probs = raw_probs
        if clean:
            cleaned = self._clean(text)
            inputs = self.tokenizer(
                [cleaned], padding=True, truncation=True, max_length=128, return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                probs = _softmax(self.model(**inputs).logits[0].cpu().numpy())

        cleaned = cleaned or text
        confidences = {lbl: float(probs[i]) for i, lbl in enumerate(self.labels)}
        predicted = max(confidences, key=confidences.get)
        ordered = sorted(confidences.items(), key=lambda kv: kv[1], reverse=True)
        return cleaned, predicted, [(lbl, float(conf)) for lbl, conf in ordered]


service = AraBERTService()


def predict_fn(text: str, clean: bool = True):
    _, predicted, probs = service.predict(text, clean=clean)
    return predicted, probs


demo = gr.Interface(
    fn=predict_fn,
    inputs=[
        gr.Textbox(
            lines=2,
            placeholder="Write an Arabic tweet or sentence... e.g. المنتج رائع وجودته ممتازة",
            label="Tweet / sentence",
        ),
        gr.Checkbox(
            value=True,
            label="Apply Arabic preprocessor (remove emoji/mentions/URLs)",
        ),
    ],
    outputs=[
        gr.Label(num_top_classes=4, label="Predicted sentiment"),
        gr.Dataframe(
            headers=["Label", "Confidence"],
            type="array",
            label="All class probabilities",
        ),
    ],
    examples=[
        ["المنتج رائع وجودته ممتازة، أنصح به بشدة.", True],
        ["الخدمة سيئة جداً والطلب وصل متأخراً.", True],
        ["وصل المنتج اليوم.", True],
        ["المنتج ممتاز لكن الخدمة سيئة.", True],
        ["المنتج très bon mais الخدمة سيئة.", True],
    ],
    title="AraBERT Arabic Sentiment",
    description=(
        "Try the fine-tuned Arabic sentiment model (**Negative / Neutral / Positive / Mixed**) "
        "fine-tuned from **AraBERTv02-twitter** on **ArSAS**. Use the checkbox to compare raw vs "
        "preprocessed text."
    ),
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
