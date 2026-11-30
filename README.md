# EggPhishing

Personal learning project: using language models to recognize phishing attacks.

**Status:** Phase 0 (environment and data smoke test) checks pass.

## Problem
_TODO_

## Data
Raw data is not committed. Place it as follows:

| Folder | File | Dataset | Rows | Labels |
|---|---|---|---|---|
| `data/raw/sms/` | `spam.csv` | [SMS Smishing Collection (Kaggle, galactus007)](https://www.kaggle.com/datasets/galactus007/sms-smishing-collection-data-set), requires a Kaggle login | 5,572 | 4,825 ham / 747 spam |
| `data/raw/phishing/` | `Phishing_Email.csv` | [Phishing email dataset (Hugging Face, zefang-liu)](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset), LGPL-3.0 | 18,650 | 11,322 safe / 7,328 phishing |

Columns:
- SMS: `v1` is the label and `v2` the text. Three `Unnamed` columns hold overflow text for a few rows.
- Email: `Email Text` and `Email Type`.

## Method
_TODO_

## Results
No models trained yet. See the [data smoke test](notebooks/00_smoke_test.ipynb) and the [GPU check](reports/phase0_gpu_check.md).

## Limitations
Known data issues, not yet cleaned:
- The SMS data is labeled ham/spam only, with no separate smishing label.
- Repeated texts: 403 in the SMS data and 1,112 rows in the email data (including some empty ones).
- 16 emails have no text.

## Business Value
_TODO_

## How to Run
Requires Python 3.12 (the versions pinned in `requirements.txt` were installed on it). PyTorch is the CUDA 13.2 build, tested on an NVIDIA GTX 1650 (4 GB). No separate CUDA toolkit was needed.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# data smoke test
jupyter nbconvert --to notebook --execute --inplace notebooks/00_smoke_test.ipynb

# GPU check (downloads distilbert-base-uncased on first run)
python src/gpu_check.py
```
