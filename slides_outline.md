# AraBERT — Challenges, Use Cases & a 5-Minute TP

**Format:** 9 slides + live notebook demo + backup slide  
**Suggested total time:** 12–15 minutes (challenges ≈ 4 min, use cases ≈ 2 min, TP + demo ≈ 5 min, takeaway ≈ 1 min)  
**Language:** English narration, Arabic examples and bilingual key terms  
**Notebook:** `demo_arabert_5min.ipynb`

> **If you only have 5 minutes:** present **Slide 7 + Slide 8** and run **Part A** of the notebook.  
> Slides 1–6 are the context; Slide 9 is the takeaway.

---

## Slide 1 — Title + What is AraBERT?

**Time:** 1 min

**On the slide**
- Title: **AraBERT in Practice — Challenges, Use Cases & a 5-Minute TP**
- Subtitle: *Arabic BERT for Arabic language understanding*
- Three numbers:
  - **136M** parameters (BERT-base architecture)
  - **64k** Arabic WordPiece vocabulary
  - **77 GB / 8.6B words** of Arabic pretraining data
- Arabic line: **عربي أصيل، ليس ترجمة**

**Visual**
- Simple model icon with three stat boxes.
- Optional: AraBERT logo from the official GitHub.

**Speaker notes**
> AraBERT is not a translated BERT. It keeps the BERT-base architecture — 12 layers, 768 hidden units — but it is pretrained from scratch on a large Arabic corpus with an Arabic-specific vocabulary. That is the core idea: same recipe, Arabic data.

**Transition**
> But Arabic is not a single, uniform language. That creates three families of challenges.

---

## Slide 2 — Challenge 1: Diglossia (اللهجات)

**Time:** 1 min 30 s

**On the slide**
- Arabic is a continuum: **Modern Standard Arabic (MSA)** ↔ **dialects**.
- Four examples:

| Variety | Example | Translation |
|---|---|---|
| MSA | المنتج رائع وجودته ممتازة | The product is wonderful and its quality is excellent. |
| Jordanian | كله رائع بجد ربنا يكرمك | It is all really wonderful, may God reward you. |
| Egyptian | المنتج جامد جداً والخدمة زي الفل | The product is really awesome and the service is great. |
| Maghrebi | المنتج مليح بزاف والخدمة شابة | The product is very good and the service is great. |

- **Impact:** the same sentiment is expressed with different words, grammar and spelling.
- **AraBERT's response:** 77 GB of MSA/web text + a Twitter variant trained on **60M multi-dialect tweets**.
- **Remaining limit:** not all dialects are equally covered; Maghrebi and code-switched text remain hard.

**Visual**
- Four colored dialect cards, one example per card.
- Small callout: “MSA is the textbook; dialects are the street.”

**Speaker notes**
> This is the first challenge: what we call “Arabic” is a family of varieties. A model trained mostly on MSA can look strong on news and weak on a Jordanian tweet. AraBERT added a Twitter variant with 60 million dialectal tweets, which helps — but it does not solve the problem for every dialect.

**Transition**
> Even inside one dialect, the same word can be written in several ways.

---

## Slide 3 — Challenge 2: Orthography & Morphology (الكتابة والصرف)

**Time:** 1 min 30 s

**On the slide**
- **Orthographic variation**
  - Diacritics: المُنْتَج ↔ المنتج
  - Alef forms: أ / إ / آ / ا
  - Ya / alef maqsura: ى ↔ ي
  - Ta marbuta: ة ↔ ه
  - Tatweel / elongation: رااااائع
  - Arabizi: *el produit hada 3jebni bzaf*
  - Code-switching: المنتج très bon mais الخدمة سيئة
- **Morphology:** Arabic is agglutinative.
  - وبالمنتج = و + ب + ال + منتج
  - One surface form can carry several morphemes.
- **AraBERT's response**
  - Normalization + 64k WordPiece vocabulary.
  - AraBERTv1 uses Farasa segmentation; v0.2 does not.
  - Subword tokenization limits unknown words.

**Visual**
- A “before → after” normalization strip.
- A tokenization comparison: one Arabic sentence split by AraBERT vs mBERT.

**Speaker notes**
> Arabic text is ambiguous at the character level: the same word may carry diacritics, use a different alef, or add a tatweel for emphasis. On top of that, Arabic packs prefixes and suffixes into one word. A 64k Arabic vocabulary and subword tokenization are how AraBERT handles this. In the notebook, we will see the preprocessing step and the token counts.

**Transition**
> The third challenge is not only linguistic — it is about data and evaluation.

---

## Slide 4 — Challenge 3: Data, Ambiguity & Compute

**Time:** 1 min

**On the slide**
- **Data problems**
  - Labeled Arabic data is scarce and expensive.
  - Labels are noisy: neutral vs objective, mixed sentiment, sarcasm.
  - Domain shift: reviews ≠ tweets ≠ news ≠ medical text.
- **Ambiguity examples**
  - “عظيم جداً... طلبت المنتج قبل شهر ووصل اليوم مكسور”
  - Literal words are positive; the meaning is negative.
- **Compute reality**
  - Pretraining: 77 GB, 200M sentences, TPU/GPU cluster.
  - Fine-tuning: a few thousand labels, minutes on a free GPU.
- **The transfer-learning answer**
  - Pretrain once → fine-tune many times.

**Visual**
- Two-column comparison: “Pretraining (expensive)” vs “Fine-tuning (cheap)”.
- A small pipeline: 20k labelled tweets → fine-tune → usable classifier.

**Speaker notes**
> The economic challenge is the interesting one. Nobody in this room will pretrain AraBERT from scratch. But with about twenty thousand labelled tweets we can fine-tune it on a free GPU. That is exactly what the TP does. The hard part is not the code — it is the data quality.

**Transition**
> So where is AraBERT actually used?

---

## Slide 5 — Use Cases: What AraBERT Is Used For

**Time:** 1 min 30 s

**On the slide — six cards**

| Use case | What it does | Example data |
|---|---|---|
| **Sentiment analysis** | positive / negative / neutral / mixed | ArSAS, AJGT, ASTD, HARD, LABR |
| **Hate speech & moderation** | hate / offensive / neutral | OSACT |
| **Named Entity Recognition** | persons, places, organizations | ANERcorp |
| **Question answering** | answer span from a document | Arabic-SQuAD, ARCD |
| **Fake news / claim detection** | credible / not credible | Arabic news datasets |
| **Chatbots & intent detection** | classify the user's request | custom business data |

- **Note:** AraBERT is an **encoder** — it is built for understanding tasks. For generation, the same family provides **AraGPT2**.

**Visual**
- 2×3 grid of icons.
- Highlight “Sentiment analysis” as the TP task.

**Speaker notes**
> All of these are classification or span-prediction tasks. The model is the same; the dataset and the head change. Today we demonstrate sentiment analysis because it is the fastest to understand and to evaluate.

**Transition**
> And that is the key idea: one recipe, many tasks.

---

## Slide 6 — One Recipe, Many Tasks

**Time:** 30 s

**On the slide**

| Task | Output | Head | Example data |
|---|---|---|---|
| Sentiment | label | sequence classification | ArSAS / AJGT / ASTD |
| Hate speech | label | sequence classification | OSACT |
| NER | B-PER, I-LOC, … | token classification | ANERcorp |
| QA | start / end span | span prediction | Arabic-SQuAD |
| Fake news | label | sequence classification | news corpora |
| Intent | label | sequence classification | custom |

- Same pipeline: **preprocess → tokenize → AraBERT encoder → task head → fine-tune**
- Change the dataset, the number of labels, and the head.

**Visual**
- One pipeline diagram with six output branches.

**Speaker notes**
> This is the slide to remember. AraBERT is not a sentiment model. It is a pretrained Arabic encoder. You plug a small task-specific head on top and fine-tune. The rest of the recipe is identical.

**Transition**
> Let us do exactly that in five minutes.

---

## Slide 7 — TP: From a Tweet to a Prediction

**Time:** 1 min

**On the slide**
- Evaluation dataset: **ArSAS — Arabic Sentiment Analysis Corpus**
  - 19,897 Arabic tweets
  - 4 labels: **Negative** 37% · **Neutral** 35% · **Positive** 22% · **Mixed** 6%
  - Dialects, emojis, URLs, mentions: real tweet noise
- Pipeline diagram:
  - **tweet → preprocess → tokenize → AraBERTv02-twitter → [CLS] → linear → 4 labels**
- Three-line inference:

```python
from transformers import pipeline
clf = pipeline("text-classification",
               model="PRAli22/AraBert-Arabic-Sentiment-Analysis")
clf("المنتج رائع جداً")
```

- “Live demo →”

**Visual**
- Pipeline diagram with the [CLS] vector highlighted.
- Left: raw tweet; right: label + confidence.
- Small callout: “Why 4 classes? Because real tweets are not always positive or negative.”

**Speaker notes**
> For the live demo we use a public checkpoint already fine-tuned for four-class Arabic tweet sentiment. We evaluate it on ArSAS, a corpus of about twenty thousand Arabic tweets. Four labels make the task realistic: a tweet can be neutral, or it can mix praise and criticism. The notebook also contains the full training code; in the interest of time we run inference live and show the training results on the next slide.

**Transition**
> Let us open the notebook.

---

## Slide 8 — Live Demo + Under the Hood

**Time:** 2 min

**On the slide (or shown from the notebook)**
- Prediction table: 6 tweets × 4 classes, label + confidence.
- Preprocessing: before / after.
- Tokenizer comparison: AraBERT vs mBERT.
- Fine-tuning recipe (same in Part B):
  - `bert-base-arabertv02-twitter`
  - 2 epochs, lr 2e-5, batch 16, max_len 96
  - 4 labels: Negative / Neutral / Positive / Mixed
- Results on the ArSAS hold-out split (1,990 tweets):
  - Accuracy: **85.3%**
  - Macro-F1: **0.748**
  - TF-IDF + Logistic Regression baseline: **73.7% / 0.639**
  - Checkpoint card: 80.0% / 0.65 on a different split
  - Confusion matrix: `figures/confusion_matrix.png`
- One failure example: mixed sentiment collapses to one side.

**Visual**
- Notebook on the left, slide with metrics on the right.
- Confusion matrix; highlight the `Mixed` row.
- Optional: `figures/model_comparison.png` — AraBERT vs TF-IDF.

**Speaker notes**
> The model is already fine-tuned; here is the recipe and the result. AraBERT reaches 85.3% on our hold-out, about eleven points above a strong TF-IDF baseline. But the interesting part is not the accuracy number — it is the errors. Watch the mixed sentence: “the product is excellent but the service is bad.” The model tends to pick one side instead of `Mixed`. That is the link back to the challenges: real Arabic text is ambiguous, and a single label often cannot capture it.

**Transition**
> So what should we take away?

---

## Slide 9 — Limits & Takeaway

**Time:** 1 min

**On the slide**
- **Limits**
  - Sarcasm and mixed sentiment remain hard.
  - Dialect coverage is uneven.
  - Code-switching and Arabizi are still weak.
  - A high confidence score is not a guarantee.
- **Takeaway**
  - Arabic-specific pretraining + a small task head + good data = a strong baseline.
  - The TP is a template: swap the dataset and the head for another use case.
- **One-line close:** *“AraBERT gives you a strong Arabic prior — the rest is data and evaluation.”*

**Visual**
- Two failure examples with predicted vs true labels.
- A final pipeline icon.

**Speaker notes**
> AraBERT is a strong starting point, not a magic solution. The model inherits the biases and gaps of its pretraining data. The practical lesson is: use the Arabic-specific prior, fine-tune on your domain, and always inspect the errors.

---

## Backup slide — Full TP Recipe

**Use only if asked “how exactly?”**

```python
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer)

model_name = "aubmindlab/bert-base-arabertv02-twitter"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=4,
    id2label={0: "Negative", 1: "Neutral", 2: "Positive", 3: "Mixed"},
)

train_enc = tokenizer(train_texts, truncation=True, padding=True, max_length=96)
test_enc  = tokenizer(test_texts,  truncation=True, padding=True, max_length=96)

args = TrainingArguments(
    output_dir="arsas-arabert",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    num_train_epochs=2,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="no",
    report_to="none",
)

trainer = Trainer(model=model, args=args,
                  train_dataset=train_ds, eval_dataset=test_ds,
                  compute_metrics=compute_metrics)
trainer.train()
```

**Talking point**
> The full notebook runs this on ~16k training tweets in about 10–15 minutes on a Colab T4. On CPU it takes longer but still works.

---

## Presentation checklist

- [ ] Open Colab **before** the session and run the setup cell.
- [ ] Run Part A once end-to-end; keep the outputs.
- [ ] Pre-download the demo checkpoint and mBERT (run Part A once).
- [ ] Have screenshots of the prediction table, tokenizer comparison, and confusion matrix.
- [ ] Have a 60–90 second screen recording as a fallback.
- [ ] Check Arabic rendering in the browser (tables are RTL; chart labels are English).
- [ ] Keep the notebook scrolled to Part A; do not scroll into the full TP by accident.
- [ ] Decide whether to run the optional live fine-tuning cell (GPU + time permitting).
