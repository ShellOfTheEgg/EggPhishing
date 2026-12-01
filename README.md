# EggPhishing

Personal learning project: using language models to recognize phishing attacks.

**Status:** Phase 1 (data, leakage-aware split, baseline) complete. Classic models are next.

## Problem
_TODO_

## Data
SMS subset of [`redasers/difraud`](https://huggingface.co/datasets/redasers/difraud) (MIT license), pinned to revision `f8fa04a`: 6,574 messages with a binary label, 5,300 non-deceptive (0) and 1,274 deceptive (1, spam and smishing together). Message text is not committed.

**Split.** The upstream split leaks near-duplicates, so the files are pooled and split again by `src/make_split.py` (seed 42). Two messages are put in the same group when their character n-gram TF-IDF cosine similarity (numbers and URLs masked) is 0.6 or higher, or when they share a phone number, short code or web domain. Each group goes to one split. Groups with more than 20 messages always go to train; the rest fill test and val per class, about 10% of each class each (seed 42). No sender or time fields exist.

| Split | Rows | Deceptive | Groups |
|---|---|---|---|
| train | 5,264 | 1,026 | 3,597 |
| val | 656 | 126 | 472 |
| test | 654 | 122 | 509 |

Known limits: val and test contain no large campaigns, so they measure performance on smaller and rarer ones and differ in distribution from train. Reworded campaigns with new numbers can still span splits. See the [dataset card](reports/phase1_dataset_card.md) and the [EDA notebook](notebooks/01_eda.ipynb).

## Method
_TODO_

## Results
No models trained yet. Baseline that always predicts "non-deceptive" (positive class: deceptive):

| Model | Split | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| Majority class | val | 0.000 | 0.000 | 0.000 | 0.192 |
| Majority class | test | 0.000 | 0.000 | 0.000 | 0.187 |

Precision is undefined with no positive predictions and is reported as 0. Environment proof: [GPU check](reports/phase0_gpu_check.md).

## Limitations
_TODO_

## Business Value
_TODO_

## How to Run
Requires Python 3.12 (the versions pinned in `requirements.txt` were installed on it). PyTorch is the CUDA 13.2 build, tested on an NVIDIA GTX 1650 (4 GB). No separate CUDA toolkit was needed.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# build the split: downloads to data/raw/difraud_sms/, writes to data/processed/,
# and fails if the result differs from the committed manifest
python src/make_split.py

# EDA, leakage audit and baseline (run the split first)
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

# GPU check (downloads distilbert-base-uncased on first run)
python src/gpu_check.py
```
