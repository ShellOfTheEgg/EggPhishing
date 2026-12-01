"""Build the frozen train/val/test split of the difraud SMS subset.

Messages that are near-duplicates, or share a phone number, short code or domain, stay in one split.
Groups with more than 20 messages are always in train.

Run from anywhere: python src/make_split.py
If data/processed/split_manifest.* exists, the rebuilt split must match it exactly.
"""
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

REPO = "redasers/difraud"
REVISION = "f8fa04aff083aa22c6878d005b4655e34a4cbd85"
FILES = ["sms/train.jsonl", "sms/validation.jsonl", "sms/test.jsonl"]
SEED = 42
THRESHOLD = 0.6  # cosine similarity at or above this puts two messages in one group
MAX_HELD_OUT_GROUP = 20  # larger groups go to train, so one campaign cannot dominate val or test
HELD_OUT_SHARE = 0.1  # val and test each get about this share of each class
MAX_SHARE_GAP = 0.03  # self-check: deceptive share of val and test versus all rows
SPLITS = ["train", "val", "test"]

# web hosts: anything after http/www, or a bare name ending in an unambiguous suffix
# (bare ".in", ".me" etc. are not matched: "meet.in case" would count as a domain)
HOST = re.compile(r"(?:https?[:/]+|www\.)\s*((?:[a-z0-9-]+\.)+[a-z0-9-]+)"
                  r"|((?:[a-z0-9-]+\.)+(?:com|net|org\.uk|org|co\.uk|biz|info|mobi|tv)(?![a-z])"
                  r"|\b(?:sms\.ac|gov\.uk)(?![a-z]))")
# text glued onto a host with no space: "x.com1win150", "x.com.subs16", "x.com.t"
GLUED = re.compile(r"(?<=\.com|\.net|\.org|o\.uk)(?:\.?[a-z]*\d.*|\.[a-z]$)")
# excluded because each one linked unrelated messages: free e-mail providers, web-SMS gateways
# whose name is a footer on personal texts, and a URL shortener
GENERIC_DOMAINS = {"gmail.com", "hotmail.com", "fullonsms.com", "indyarocks.com", "bit.ly"}
NUMBERS = [  # applied in order, each match is removed so its parts are not found again
    re.compile(r"(?<![\d.,])(?:\+?44[ -]?|0)(?:[ -]?\d){9,10}(?!\d)"),  # spaced/hyphenated, UK style
    re.compile(r"(?<!\d)\d{3}[ -]\d{3}[ -]\d{4}(?!\d)"),  # 3-3-4
    re.compile(r"\d{5,}"),  # unbroken phone number or short code
]
# audit only: any 5+ digits with loose separators, any "name . suffix" even with spaces
LOOSE_NUMBER = re.compile(r"\d(?:[\s().,/-]{0,2}\d){4,}")
LOOSE_DOMAIN = re.compile(r"[a-z0-9-]+\s?\.\s?(?:com|net|org|co|uk|in|tv|biz|info|mobi|me|ly|gd|gl|ac)(?![a-z])")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/difraud_sms"
OUT = ROOT / "data/processed"


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load():
    """Pool the three upstream files. Only these plain JSONL files are fetched; no repo code runs."""
    frames = []
    for name in FILES:
        path = RAW / name
        if not path.exists():
            hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION, local_dir=RAW)
        # split on "\n" only: str.splitlines would also break on unicode separators inside a message
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
        frames.append(pd.DataFrame(rows).assign(upstream=name.split("/")[1].split(".")[0]))
    df = pd.concat(frames, ignore_index=True)
    assert df.text.map(lambda t: isinstance(t, str) and bool(t.strip())).all(), "empty or non-string text"
    assert df.label.isin([0, 1]).all(), "missing or non-binary label"
    df["sha256"] = df.text.map(sha)
    assert df.sha256.is_unique, "exact duplicate texts"
    return df.sort_values("sha256", ignore_index=True)  # row order independent of upstream file order


def normalize(text):
    """Hide what smishing templates vary: URLs, numbers, case, punctuation, broken characters."""
    t = re.sub(r"(https?://|www\.)\S+|\b[\w-]+\.(com|co\.uk|net|org)\b\S*", " url ", text.lower())
    t = re.sub(r"\d[\d,.]*", "0", t)
    return " ".join(re.sub(r"[^a-z0-9]+", " ", t).split()) or text  # emoticon-only messages stay as-is


def payloads(text):
    """Phone numbers, short codes and web domains a message asks the reader to use."""
    found = set()
    # "sms. ac" is written with a space in several messages; found by the loose audit pattern
    for match in HOST.finditer(re.sub(r"\bsms\. ac\b", "sms.ac", text.lower())):
        labels = GLUED.sub("", match[1] or match[2]).removeprefix("www.").split(".")
        keep = 3 if len(labels) > 2 and len(labels[-1]) == 2 and labels[-2] in ("co", "org", "ac") else 2
        if all(part.isdigit() for part in labels):
            keep = len(labels)  # IP address
        found.add(".".join(labels[-keep:]))
    for pattern in NUMBERS:
        matches, text = pattern.findall(text), pattern.sub(" | ", text)
        for match in matches:
            digits = re.sub(r"\D", "", match)
            if digits.startswith("44") and len(digits) >= 12:
                digits = "0" + digits[2:]  # +44 7... and 07... are the same number
            found.add(digits)
    return found - GENERIC_DOMAINS


def loose_payloads(text):
    """Deliberately over-matching version of payloads(), to measure what grouping missed."""
    low = text.lower()
    found = {re.sub(r"\D", "", m) for m in LOOSE_NUMBER.findall(low)}
    return found | {re.sub(r"\s", "", m) for m in LOOSE_DOMAIN.findall(low)}


def link(sim, texts, threshold=THRESHOLD):
    """Adjacency matrix: near-duplicate text, or a shared payload."""
    linked = sim >= threshold
    owners = {}
    for i, text in enumerate(texts):
        for value in payloads(text):
            owners.setdefault(value, []).append(i)
    for rows in owners.values():
        linked[rows[0], rows] = linked[rows, rows[0]] = True
    return linked


def similarity(texts):
    """Pairwise cosine similarity of character 3-5 gram TF-IDF vectors (dense; fine for a few thousand rows)."""
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform([normalize(t) for t in texts])
    return (X @ X.T).toarray()


def word_jaccard(texts):
    """Second, different measure (shared share of distinct words), used only to audit the finished split."""
    X = CountVectorizer(binary=True, token_pattern=r"\S+").fit_transform([normalize(t) for t in texts])
    shared = (X @ X.T).toarray().astype(float)
    size = np.diag(shared).copy()
    return shared / np.maximum(size[:, None] + size[None, :] - shared, 1)


def cross_split(matrix, split):
    """For each pair of splits, how close is every message of the second to its nearest one in the first."""
    result = {}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        best = matrix[np.ix_(split == b, split == a)].max(axis=1)
        result[f"{b}_vs_{a}"] = {
            "max": round(float(best.max()), 4),
            "median": round(float(np.median(best)), 4),
            **{f"n_ge_{t}": int((best >= t).sum()) for t in (0.5, 0.6, 0.7, 0.8, 0.9)},
        }
    return result


def shared_payloads(df, extract):
    """Per pair of splits and class: held-out messages sharing a value with any message of the other split."""
    values = df.text.map(extract)
    result = {}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        seen = set().union(*values[df.split == a])
        hit = (df.split == b) & values.map(lambda v: bool(v & seen))
        result[f"{b}_vs_{a}"] = {"non_deceptive": int((hit & (df.label == 0)).sum()),
                                 "deceptive": int((hit & (df.label == 1)).sum())}
    return result


def assign_splits(df):
    """Whole groups only. Per class: shuffle the small groups, fill test, then val; all else is train."""
    groups = df.groupby("group").label.agg(["size", "mean"])
    group_class = (groups["mean"] >= 0.5).astype(int)  # majority label; a tie counts as deceptive
    split = pd.Series("train", index=groups.index)
    rng = np.random.default_rng(SEED)
    for label in (0, 1):
        target = round(HELD_OUT_SHARE * (df.label == label).sum())
        small = groups.index[(group_class == label) & (groups["size"] <= MAX_HELD_OUT_GROUP)]
        order = rng.permutation(small)
        filled = groups["size"][order].cumsum()
        # a group that would cross a boundary falls into the next part, so a split never exceeds its target
        split[filled.index[filled <= target]] = "test"
        in_test = filled[filled <= target].max()
        split[filled.index[(filled > target) & (filled <= in_test + target)]] = "val"
    return df.group.map(split)


def build():
    df = load()
    sim = similarity(df.text)
    # connected components: if A~B and B~C, all three share a group even if A and C are less alike
    _, df["group"] = connected_components(link(sim, df.text), directed=False)
    df["split"] = assign_splits(df)
    check(df, sim)

    sizes = df.group.value_counts()
    mixed = df.groupby("group").label.nunique() > 1
    info = {
        "dataset": REPO,
        "revision": REVISION,
        "files": FILES,
        "seed": SEED,
        "grouping": {
            "method": "link messages with TF-IDF char_wb 3-5 gram cosine >= threshold on normalized text "
                      "(URLs and numbers masked) or a shared payload (web domain, 5+ digit number); "
                      "connected components; groups over the size cutoff go to train; per class, the other groups "
                      "are shuffled and fill test, then val, up to the held-out share of that class; rest train",
            "threshold": THRESHOLD,
            "max_held_out_group": MAX_HELD_OUT_GROUP,
            "held_out_share_per_class": HELD_OUT_SHARE,
            "group_class_rule": "majority label; a tie counts as deceptive",
            "large_groups_in_train": int((sizes > MAX_HELD_OUT_GROUP).sum()),
            "large_group_rows": {
                "non_deceptive": int((df.label[df.group.map(sizes) > MAX_HELD_OUT_GROUP] == 0).sum()),
                "deceptive": int(df.label[df.group.map(sizes) > MAX_HELD_OUT_GROUP].sum())},
            "excluded_domains": sorted(GENERIC_DOMAINS),
            "rows_with_payload": int(df.text.map(payloads).map(bool).sum()),
            "groups_total": int(len(sizes)),
            "groups_multi_row": int((sizes > 1).sum()),
            "rows_in_multi_row_groups": int(sizes[sizes > 1].sum()),
            "largest_group": int(sizes.max()),
            "five_largest_groups": [int(n) for n in sizes.head(5)],
            "groups_with_both_labels": int(mixed.sum()),
        },
        "splits": {
            s: {"rows": len(d), "non_deceptive": int((d.label == 0).sum()), "deceptive": int(d.label.sum()),
                "deceptive_share": round(float(d.label.mean()), 4), "groups": int(d.group.nunique())}
            for s, d in ((s, df[df.split == s]) for s in SPLITS)
        },
        "cross_split_cosine": cross_split(sim, df.split.to_numpy()),
        "cross_split_word_jaccard": cross_split(word_jaccard(df.text), df.split.to_numpy()),
        "cross_split_loose_payload": shared_payloads(df, loose_payloads),
    }
    return df, info


def check_payloads():
    """Extractor cases with made-up numbers and domains."""
    cases = {
        "Call 0900 123 4567 now": {"09001234567"},
        "ring 0900-123-45-67 today": {"09001234567"},
        "reply to +44 7700 900123": {"07700900123"},
        "or +447700900123": {"07700900123"},
        "call 09001234567 16+ only": {"09001234567"},
        "txt WIN to 55512 150p": {"55512"},
        "dial 999 555 0134": {"9995550134"},
        "go to http://www.pay.fakebank.co.uk/login": {"fakebank.co.uk"},
        "see WWW.Made-Up.com1win now": {"made-up.com"},
        "see http://made-up.com.subs16+ or made-up.com.t": {"made-up.com"},
        "tap https://zz.example.xyz/a": {"example.xyz"},
        "visit prizes.example.net today": {"example.net"},
        "mail me: someone@gmail.com": set(),
        "meet.in case you win 5,000 in 2004": set(),
        "si.como no": set(),
        "visit SMS. ac/u/abc or gov.uk/pay": {"sms.ac", "gov.uk"},
        "read fake-charity.org.uk today": {"fake-charity.org.uk"},
    }
    for text, want in cases.items():
        assert payloads(text) == want, f"{text!r}: {payloads(text)} != {want}"


def check(df, sim):
    """Leakage self-check."""
    check_payloads()
    assert not any(n["non_deceptive"] + n["deceptive"] for n in shared_payloads(df, payloads).values()), \
        "a payload is in two splits"
    assert df.sha256.eq(df.text.map(sha)).all(), "hash does not match text"
    assert df.groupby("sha256").split.nunique().max() == 1, "a message is in two splits"
    assert df.groupby("group").split.nunique().max() == 1, "a near-duplicate group is in two splits"
    group_size = df.group.map(df.group.value_counts())
    assert group_size[df.split != "train"].max() <= MAX_HELD_OUT_GROUP, "a large group is in val or test"
    for s in ("val", "test"):
        gap = abs(df.label[df.split == s].mean() - df.label.mean())
        assert gap <= MAX_SHARE_GAP, f"{s} deceptive share is {gap:.3f} from the overall share"
    split = df.split.to_numpy()
    assert not ((sim >= THRESHOLD) & (split[:, None] != split[None, :])).any(), "near-duplicate pair across splits"


def main():
    df, info = build()
    manifest = df[["sha256", "label", "split"]].to_csv(index=False, lineterminator="\n")
    csv_path, json_path = OUT / "split_manifest.csv", OUT / "split_manifest.json"
    # verify before writing anything, so a frozen manifest is never overwritten
    if csv_path.exists() and csv_path.read_text() != manifest:
        sys.exit(f"MISMATCH: rebuilt split differs from {csv_path}. Nothing written.")
    if json_path.exists() and json.loads(json_path.read_text()) != info:
        sys.exit(f"MISMATCH: rebuilt summary differs from {json_path}. Nothing written.")
    frozen = csv_path.exists() and json_path.exists()

    OUT.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        csv_path.write_text(manifest)
    if not json_path.exists():
        json_path.write_text(json.dumps(info, indent=2) + "\n")
    expected = pd.read_csv(io.StringIO(manifest))
    for s in SPLITS:
        path = OUT / f"{s}.csv"
        df.loc[df.split == s, ["text", "label", "group"]].to_csv(path, index=False)
        back = pd.read_csv(path, keep_default_na=False)  # otherwise a message such as "NA" loads as missing
        want = expected[expected.split == s]
        assert back.text.map(sha).tolist() == want.sha256.tolist(), f"{path} does not match the manifest"
        assert back.label.tolist() == want.label.tolist(), f"{path} labels do not match the manifest"

    print("verified against existing manifest" if frozen else "manifest written")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
