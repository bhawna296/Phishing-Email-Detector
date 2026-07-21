[README.md](https://github.com/user-attachments/files/30230591/README.md)
# Phishing Email Detection Model

A scikit-learn pipeline that classifies emails as **Phishing** or **Safe**
using a combination of TF-IDF text features and hand-engineered signals
(URL structure, urgency keywords, sender domain patterns).

## Project structure

| File | Purpose |
|---|---|
| `generate_dataset.py` | Generates `emails.csv`, a synthetic labeled dataset (see note below) |
| `features.py` | Extracts URL/keyword/sender features from raw email text |
| `train_model.py` | Trains the model, prints accuracy + confusion matrix, saves `phishing_model.joblib` |
| `predict.py` | Classifies a new email (CLI args or interactive mode) |
| `emails.csv` | The generated dataset (600 emails, 300/300 split) |
| `confusion_matrix.png` | Confusion matrix from the last training run |
| `phishing_model.joblib` | The trained, ready-to-use model |

## About the dataset

This sandbox has no internet access to pull down a real phishing corpus
(e.g. Nazario's phishing corpus or Kaggle's phishing email datasets), so
`generate_dataset.py` builds a **synthetic but realistic** dataset instead:
phishing emails follow common real-world patterns (urgency language,
credential requests, IP-based/shortened/lookalike-domain links), while
legitimate emails are normal business/personal correspondence.

**If you have access to a real dataset**, just replace `emails.csv` with
your own file with `subject`, `body`, `sender`, `label` columns
(`label` = `phishing` or `legit`) and skip straight to `train_model.py`.
Everything downstream works the same way.

## Features used

**Engineered features** (`features.py`):
- `num_urls`, `has_ip_url`, `has_shortener`, `has_https_url`, `avg_subdomains`
- `urgent_keyword_count` (urgency/credential-request phrases), `exclamation_count`
- `text_length`, `uppercase_ratio`, `has_dollar_sign`
- `sender_domain_suspicious` (crude heuristic on sending domain)

**Text features**: TF-IDF over subject + body (unigrams + bigrams, 3000 features).

Both are combined via a `ColumnTransformer` and fed into a
`LogisticRegression` (default) or `RandomForestClassifier`.

## Setup

```bash
pip install scikit-learn pandas numpy matplotlib joblib
```

## Usage

```bash
# 1. Generate the dataset
python3 generate_dataset.py

# 2. Train + evaluate
python3 train_model.py --model logreg
# or
python3 train_model.py --model randomforest

# 3. Classify a new email
python3 predict.py \
  --subject "Your account is suspended" \
  --body "Click here to verify: http://192.168.4.55/login/verify" \
  --sender "security@paypal-verify-alert.com"

# or interactively
python3 predict.py --interactive
```

`train_model.py` prints accuracy, a full classification report, and a
text confusion matrix, and saves `confusion_matrix.png`.

## Results

On this synthetic dataset: **100% accuracy** on the held-out test set
(150 emails), precision/recall/F1 all 1.00 for both classes.

**Be skeptical of that number.** 100% is a sign the synthetic phishing
and legit templates are too cleanly separable, not that the model has
solved phishing detection. Real-world email is far messier — legitimate
marketing emails use urgency too ("Sale ends tonight!"), and sophisticated
phishing avoids obvious red flags. Treat this as a demonstration of the
*pipeline*, not a production-ready accuracy number.

## A bug I found (and fixed) while testing this

Worth including because it's a genuinely common ML mistake: the first
trained version scored 100% accuracy on the test set but then
**misclassified an obvious hand-written phishing email as "Safe"** —
despite it containing an IP-address URL, 6 urgency keywords, and a
suspicious sender domain.

The cause: `text_length` (raw values in the hundreds) was passed into
`LogisticRegression` unscaled, alongside TF-IDF features that live in a
0–1 range. The optimizer ended up relying almost entirely on
`text_length` crossing a threshold, with a large negative intercept to
compensate — so nearly all other signals (URLs, keywords) had
negligible real influence, even though they showed up as informative
in isolation.

**Fix**: added `StandardScaler` to the numeric feature branch of the
`ColumnTransformer` so engineered features and TF-IDF features are on
comparable scales. After the fix, the same email was correctly flagged
as phishing (93% confidence). This is why the pipeline splits
`tfidf` and `numeric` (scaled) branches explicitly in `train_model.py` —
copy that pattern if you mix TF-IDF with hand-engineered numeric
features elsewhere.

## Known remaining limitation

Testing after the fix also surfaced a real weakness: an email with an
**IP-based link but no urgency language** ("A colleague shared a
document with you...") was misclassified as safe. The model currently
leans heavily on urgency/credential-request keywords — which matches a
well-documented real weakness of keyword-driven phishing filters:
attackers who avoid urgency language and rely purely on a malicious
link can slip through. This is worth explicitly testing for and
improving if you extend the project (see below).

## Extending this project

- **Real dataset**: swap in the Nazario phishing corpus or a Kaggle
  phishing dataset for realistic noise and edge cases.
- **URL reputation**: check links against a blocklist (e.g. Google
  Safe Browsing API, PhishTank) instead of only structural heuristics.
- **Header analysis**: SPF/DKIM/DMARC pass-fail, `Reply-To` vs `From`
  mismatches, are all strong real-world phishing signals not modeled here.
- **Weight URL structure more relative to keywords** — try upweighting
  `has_ip_url`/`has_shortener` or giving them nonlinear treatment (e.g.
  RandomForest, which can pick up interactions TF-IDF+LogReg misses).
- **Word embeddings** (e.g. spaCy, sentence-transformers) instead of
  TF-IDF for semantic rather than exact-keyword matching.
- **Cross-validation** instead of a single train/test split, especially
  once using a smaller real dataset.
