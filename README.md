# AraBERT in Practice — 5-Minute TP

A compact, presentation-ready TP on **Arabic sentiment analysis with AraBERT**.

The notebook has two parts:

- **Part A — Live demo (≈4 minutes):** load a fine-tuned AraBERT, predict Arabic tweets with four sentiment labels, inspect preprocessing and tokenization, and show the training recipe + results.
- **Part B — Full TP (optional):** fine-tune `bert-base-arabertv02-twitter` on ArSAS, evaluate it, compare with a TF-IDF baseline, and analyse errors.

The slide-by-slide presentation outline is in [`slides_outline.md`](slides_outline.md).

---

## Files

```
AraBert/
├── demo_arabert_5min.ipynb      # Part A live demo + Part B full TP
├── slides_outline.md            # 9 slides + backup, with speaker notes
├── requirements.txt             # pinned local environment
├── README.md
├── scripts/
│   ├── build_notebook.py        # regenerates the notebook
│   ├── eval_public_arsas.py     # metrics + confusion matrix for the demo checkpoint
│   ├── train_arsas.py           # optional standalone fine-tuning experiment
│   └── test_demo_notebook.py    # executes Part A end-to-end
├── data/
│   └── arsas_sample.csv         # small offline sample
└── figures/
    ├── pipeline.png
    ├── tokenizer_comparison.png
    ├── confusion_matrix.png
    └── model_comparison.png
```

---

## Quick start (Google Colab)

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `demo_arabert_5min.ipynb` (File → Upload notebook).
3. Optional but recommended: **Runtime → Change runtime type → T4 GPU**.
4. Run the **setup cell** once. It installs the AraBERT preprocessor and pins `emoji==1.4.2`.
5. Run the cells in **Part A** only. That is the 5-minute path.
6. Do **not** run Part B during the presentation unless you have time and a GPU.

The first model load downloads about 550 MB. Run the setup cell and all of Part A **before** the presentation so the checkpoint and the mBERT tokenizer are cached.

---

## What Part A shows

| Cell | What it does | Why it matters |
|---|---|---|
| 1 | installs dependencies, checks GPU | environment |
| 2 | loads `PRAli22/AraBert-Arabic-Sentiment-Analysis` | a ready-to-use 4-class AraBERT |
| 3 | predicts 6 Arabic tweets with all four scores | the visible result |
| 4 | applies `ArabertPreprocessor` before/after | orthography challenge |
| 5 | compares AraBERT vs mBERT token counts | morphology/vocabulary challenge |
| 6 | shows the fine-tuning recipe + metrics + confusion matrix | the actual TP |
| 7 | tests hard cases (mixed, sarcasm, code-switching) | limits of the model |

The demo model is a public checkpoint fine-tuned for four-class Arabic tweet sentiment. We evaluate it on **ArSAS**:

- 19,897 Arabic tweets
- 4 labels: `Negative` (37%), `Neutral` (35%), `Positive` (22%), `Mixed` (6%)
- Model card: **80.03% accuracy**, **0.654 macro-F1** on its evaluation set
- Our 1,990-tweet hold-out: **85.3% accuracy**, **0.748 macro-F1**
- TF-IDF + Logistic Regression baseline on the same split: **73.7% / 0.639**

ArSAS is a good fit for the talk because it includes neutral and mixed sentiment — two cases where a binary classifier has to guess.

---

## What Part B adds

- ArSAS: 19,897 Arabic tweets, four classes.
- Stratified 80/10/10 split (~15.9k train / 2k validation / 2k test).
- AraBERT preprocessing + tokenization (`max_len=96`).
- Fine-tuning with `Trainer` (2 epochs, lr `2e-5`, batch 16).
- Accuracy, macro-F1, classification report, confusion matrix.
- Error analysis with confidence scores.
- TF-IDF + Logistic Regression baseline.
- Suggested exercises (raw vs preprocessed, Twitter vs base model, class imbalance, binary vs 4-class, sequence length).

On a Colab T4, Part B takes roughly 10–15 minutes after the model is downloaded. On CPU it is slower but still runs.

---

## Reproduce the figures and metrics

The figures used in the slides come from the public checkpoint evaluated on our own ArSAS hold-out split:

```powershell
$env:PYTHONIOENCODING="utf-8"
.\.venv\Scripts\python.exe scripts\eval_public_arsas.py
```

This writes `figures/metrics.json`, `figures/confusion_matrix.png`, and `figures/model_comparison.png`, and prints a classification report.

> **Caveat:** the checkpoint's training data is not documented in detail, and it may overlap with ArSAS. Our split is separate from the split used to fit the TF-IDF baseline, but we cannot verify that the checkpoint author excluded these exact tweets. Treat the measured score as a sanity check, not as a clean independent benchmark. The model card reports 80.03% accuracy / 0.654 macro-F1.

Optional: run a standalone fine-tuning experiment locally (slow on CPU):

```powershell
$env:ARSAS_SAMPLE_SIZE="2000"
$env:ARSAS_EPOCHS="1"
.\.venv\Scripts\python.exe scripts\train_arsas.py
```

It writes `figures/metrics_local.json` and `*_local.png` files, so it does not overwrite the public-checkpoint metrics.

---

## Local setup (optional)

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
jupyter notebook demo_arabert_5min.ipynb
```

Python 3.11 was used to build and test the notebook. A CUDA-enabled PyTorch build is recommended if you want to fine-tune locally.

---

## Try the model live (Gradio)

An interactive Gradio UI is included so you can play with the model during the talk or before the demo.

```bash
.\.venv\Scripts\python.exe app_arabert.py
```

- Open http://127.0.0.1:7860 (or on Colab: `%pip install -q gradio` then `from app_arabert import demo; demo.launch(share=True)`).
- Enter an Arabic tweet/sentence; the interface shows the predicted label and all four class probabilities.
- Toggle the checkbox to compare **raw vs preprocessed** text.
- Ships with example tweets (positive / negative / neutral / mixed / code-switched).

---

## Deploy to Vercel (optional)

The interactive Gradio app can run as a Vercel serverless function:

- `api/index.py` defines a FastAPI ASGI app that mounts the Gradio interface at the root path.
- `fastapi` and `gradio>=5,<6` are in `requirements.txt`, so Vercel auto-detects the Python/FastAPI preset and uses this file as the function entrypoint.

Deploy with the Vercel CLI:

    vercel
    vercel --prod

or via the Vercel GitHub integration by importing the repo `Gorna3a/AraBert`.

Notes:

- The first cold start downloads the AraBERT checkpoint (about 550 MB); watch the serverless bundle size limits (Fluid compute supports larger Python bundles).

---

## Presentation checklist

- [ ] Run Part A end-to-end once; keep the outputs.
- [ ] Pre-download the demo checkpoint and mBERT before the session (run Part A once).
- [ ] Keep screenshots of the prediction table, tokenizer comparison, and confusion matrix.
- [ ] Record a 60–90 second backup video.
- [ ] Check Arabic rendering in the browser (tables are RTL; figure labels are English).
- [ ] Keep the notebook scrolled to Part A.
- [ ] Have the slide outline open on a second screen or printed.

Full checklist and speaker notes: [`slides_outline.md`](slides_outline.md).

---

## Troubleshooting

**`AttributeError: module 'emoji' has no attribute 'UNICODE_EMOJI'`**  
The AraBERT preprocessor uses the old `emoji` API. Install the pinned version:

```bash
pip install "emoji==1.4.2"
```

**Model download is slow or fails**  
Run the loading cell once before the presentation. If Colab has no internet, use the pre-executed notebook and the screenshots as a fallback.

**`eval_strategy` / `evaluation_strategy` error**  
The notebook selects the correct argument automatically based on the installed `transformers` version. If you edit the code, keep that guard.

**Arabic looks reversed in a plot**  
Keep Arabic out of matplotlib labels. The notebook uses English chart labels and Arabic only in HTML tables / printed output.

**CUDA out of memory**  
Use a smaller batch size (8) or `max_len=48`. The base model is 136M parameters; a T4 handles batch 16 comfortably.

**The model predicts one label for almost everything**  
That was the failure mode of the first checkpoints we tested. The notebook uses `PRAli22/AraBert-Arabic-Sentiment-Analysis`, which produces balanced predictions across the four classes. If you swap checkpoints, always test a few clear positive, negative, neutral, and mixed sentences first.

---

## Credits

- **AraBERT** — AUB MindLab: <https://github.com/aub-mind/arabert>
- **AraBERTv02-twitter** — `aubmindlab/bert-base-arabertv02-twitter`
- **ArSAS** — Arabic Sentiment Analysis Corpus: <https://huggingface.co/datasets/arbml/ArSAS>
- **Demo checkpoint** — `PRAli22/AraBert-Arabic-Sentiment-Analysis`
