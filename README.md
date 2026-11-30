# EggPhishing

Personal learning project: using language models to recognize phishing attacks.

## Problem
_TODO_

## Data
Raw data is not committed. Place it as follows:

| Folder | Dataset |
|---|---|
| `data/raw/sms/` | [SMS Smishing Collection (Kaggle, galactus007)](https://www.kaggle.com/datasets/galactus007/sms-smishing-collection-data-set), requires a Kaggle login |
| `data/raw/phishing/` | [Phishing email dataset (Hugging Face, zefang-liu)](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset), LGPL-3.0 |

## Method
_TODO_

## Results
_TODO_

## Limitations
_TODO_

## Business Value
_TODO_

## How to Run
Requires Python 3.11+. The GPU check needs an NVIDIA GPU (tested target: GTX 1650, 4 GB).

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# data smoke test
jupyter nbconvert --to notebook --execute --inplace notebooks/00_smoke_test.ipynb

# GPU check, saved as proof
python src/gpu_check.py | tee reports/phase0_gpu_check.md
```
