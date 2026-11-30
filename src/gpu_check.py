import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))

device = torch.device("cuda")
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=2
).to(device)

batch = tok(["test message one", "test message two"],
            return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)

with torch.no_grad():
    out = model(**batch)
print("Forward pass OK, logits shape:", out.logits.shape)
