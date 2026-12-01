# Phase 1 dataset card: difraud SMS

## Source
- Hugging Face [`redasers/difraud`](https://huggingface.co/datasets/redasers/difraud), `sms/` folder only, revision `f8fa04aff083aa22c6878d005b4655e34a4cbd85`.
- Per the upstream README, it merges the UCI SMS Spam Collection (5,574 messages) with an SMS Phishing dataset (5,971) and removes the overlap.
- License: MIT, as stated on the dataset card and in `LICENSE.txt` (copyright 2023 University of Houston). The licenses of the two source collections were not checked.
- Language: mostly English, including heavy texting shorthand.

## Safety of the files
- Hugging Face's file scan marks three files `unsafe`: `phishing/train.jsonl`, `phishing/validation.jsonl`, `phishing/test.jsonl` (antivirus signatures, mostly `Html.Phishing.*`, plus a few `Email.Phishing.*` and one `Email.Trojan.*`). All three belong to the email subset, which was **not downloaded**.
- All `sms/*.jsonl` files are marked `safe` by the same antivirus scan (other scanners show `unscanned`).
- Local checks on the SMS files: valid UTF-8 JSON lines with only `text` and `label`; no HTML tags or entities and no control characters; a sample of rows read by hand showed ordinary SMS text. No local antivirus scan was run.
- The messages contain real-looking malicious links and phone numbers. Do not visit or call them.
- No code from the dataset repo is executed: only the three JSONL files are fetched and parsed with `json.loads`.

## Contents
| Label | Meaning | Rows | Share |
|---|---|---|---|
| 0 | non-deceptive (ham) | 5,300 | 80.6% |
| 1 | deceptive (spam and smishing together) | 1,274 | 19.4% |
| | total | 6,574 | |

Labels are binary. There is no separate smishing class, so smishing recall cannot be measured on its own.

Median length (train): 53 characters for non-deceptive, 147 for deceptive. See [the EDA notebook](../notebooks/01_eda.ipynb).

## Claims checked against the files
| Claim | Result |
|---|---|
| 6,574 messages, 1,274 deceptive, 5,300 not | Confirmed |
| Binary label, no missing or empty values | Confirmed |
| Exact duplicates removed | Confirmed (0), but 1 extra row differs only in case/spacing and 532 extra rows differ only in punctuation or symbols |
| "Broken unicode has been fixed" | **Not true**: 582 messages (340 ham, 242 deceptive) contain the replacement character U+FFFD, often where a pound sign or accented letter was; at least one message also has mis-decoded CJK characters |
| Stratified 80/10/10 split is usable | **Leaky**: 229 of 657 upstream validation and 259 of 658 upstream test messages have a near-duplicate (cosine >= 0.6) in upstream train, and many deceptive ones reuse its numbers or domains |

## Split logic
`src/make_split.py` does all of this:

1. Pool the three upstream files and sort rows by the SHA-256 of the text. The upstream split is ignored.
2. **Near-duplicate links.** Normalize text for comparison only (lowercase, URLs to `url`, numbers to `0`, punctuation and symbols dropped; saved text is unchanged). Link two messages when the cosine similarity of their character 3-5 gram TF-IDF vectors is 0.6 or higher. Character grams tolerate small edits such as a changed name or misspelling.
3. **Payload links.** Link messages that share a phone number or short code (5 or more digits, including spaced or hyphenated phone numbers, with `+44` read as `0`) or a web domain. Labels are not used.
4. Linked chains form one group (connected components).
5. **Large groups go to train.** Any group with more than 20 messages is assigned to train, based on size alone.
6. **Fill the held-out splits per class.** A group's class is its majority label; **a tie counts as deceptive**. For each class, the remaining groups are shuffled (seed 42) and fill test up to 10% of that class's total, then val up to another 10%. A group that would cross a boundary falls into the next part. Everything else is train. A group never crosses splits.

No sender, thread or time fields exist, so a stratified random split over these groups is used. The cutoff of 20, the seed and the rule were fixed before this split was built and were not tuned.

An earlier build let large groups fall anywhere, and one group made up 60% of deceptive test messages. A second trial stratified only the small groups together, which left val and test at 13.8% deceptive (the large groups are mostly deceptive), hence the per-class sizing.

### Payload extraction rules
- Domains are reduced to the registered name (`a.example.co.uk` becomes `example.co.uk`). Without `http` or `www`, only unambiguous endings (such as `.com`, `.net`, `.co.uk`) and the observed `sms.ac` (also written `sms. ac`) and `gov.uk` count.
- Excluded because each linked unrelated messages: `gmail.com` and `hotmail.com` (different mailbox owners; one ham and one scam), `fullonsms.com` and `indyarocks.com` (web-SMS gateway footers on personal texts), `bit.ly` (shortener).
- Money amounts, years and dates are not specifically filtered. Amounts written with commas, and 4-digit years, are too short to match. A few 5+ digit amounts and expiry dates are extracted; the shared ones seen linked related scam messages.

| Split | Rows | Non-deceptive | Deceptive | Deceptive share | Groups |
|---|---|---|---|---|---|
| train | 5,264 | 4,238 | 1,026 | 19.49% | 3,597 |
| val | 656 | 530 | 126 | 19.21% | 472 |
| test | 654 | 532 | 122 | 18.65% | 509 |

All data: 19.38% deceptive. Upstream split sizes were 5,259 / 657 / 658; membership differs.

**Frozen:** `data/processed/split_manifest.csv` (hash, label, split) and `split_manifest.json` (revision, seed, threshold, cutoff, counts, similarity results) are the record. Rerunning the script verifies against them and exits with an error on any difference. The self-check asserts that no message, near-duplicate pair, group or extracted payload is in two splits, that no group over 20 messages is in val or test, and that the val and test deceptive shares are within 3 points of the overall share. It also tests the extractor on made-up examples. The `train.csv`, `val.csv` and `test.csv` files (`text`, `label`, `group`) are local and gitignored. Read them with `keep_default_na=False`.

## Cost of this design
- **Val and test contain no large campaigns.** They measure performance on smaller and rarer campaigns and message families, and say nothing direct about the 11 largest.
- **Their distribution differs from train.** Train holds all 11 large groups (570 messages: 445 deceptive, 125 ham), so 43% of train deceptive messages belong to groups of a size never seen in val or test.
- A model gets less variety to learn from than the row counts suggest, since large groups are many copies of few templates.

## Group statistics
4,578 groups; 809 have more than one message (2,805 messages); 1,144 messages carry a payload; 5 groups carry both labels.

| Large groups (all in train) | Class | What it is |
|---|---|---|
| 189 | all deceptive | Prize, KYC and account-block scams sharing phone numbers, with similar UK-template wording |
| 73 | 72 deceptive, 1 ham | Premium-rate services (handset offers, friend invites, free-text offers) joined by shared numbers, short codes and `sms.ac` |
| 68 | all ham | Variants of one short "sorry, I will call later" reply |
| 40 | 38 deceptive, 2 ham | "Bonus points / caller prize" notices; the ham share a run of `x` characters |
| 33, 30, 29, 27, 27 | all deceptive | Further campaign groups (the 33 is video-phone offers) |
| 30, 24 | all ham | Further families of short, similar replies |

The 189 and 73 groups were inspected: their payload links are shared numbers, short codes or a domain, not chance matches.

| Split and class | Messages | Groups | Largest group | Its share of that class |
|---|---|---|---|---|
| train ham | 4,238 | 3,318 | 68 | 1.6% |
| train deceptive | 1,026 | 282 | 189 | 18.4% |
| val ham | 530 | 418 | 15 | 2.8% |
| val deceptive | 126 | 54 | 20 | 15.9% |
| test ham | 532 | 447 | 5 | 0.9% |
| test deceptive | 122 | 64 | 9 | 7.4% |

## Choosing the threshold
Group counts with both kinds of link:

| Cosine threshold | Multi-row groups | Rows in them | Largest group | Groups with both labels |
|---|---|---|---|---|
| 0.50 | 777 | 3,374 | 705 | 9 |
| 0.55 | 818 | 3,076 | 258 | 6 |
| **0.60** | 809 | 2,805 | 189 | 5 |
| 0.65 | 793 | 2,630 | 182 | 4 |
| 0.70 | 777 | 2,483 | 177 | 3 |
| payload links only | 230 | 885 | 29 | 0 |

The cut of 0.6 was chosen by reading sampled pairs (deceptive pairs from 0.6 upward were usually the same campaign) and kept when payload links were added. Grouping too little leaks, so it is on the low side, but below it groups start to chain together (258 at 0.55, 705 at 0.50).

Examples near the threshold (paraphrased, numbers masked):

| Cosine | Class | Pair | Outcome |
|---|---|---|---|
| 0.61 | deceptive | "You are a winner, final attempt to contact you, call [number]": one in pounds, one with a rupee amount and altered brand spelling | grouped |
| 0.65 | ham | Two differently worded notes asking whether a friend is around to pick something up later | grouped |
| 0.60 (just below) | ham | "I will come to your home now" against "I'm home" | separate, crosses train/val |
| 0.60 (just below) | deceptive | Two "want to chat, text [number]" premium-rate invitations with different numbers | separate, crosses train/test |
| 0.60 (just below) | deceptive | Two differently worded new-video-phone offers | separate, crosses train/test |

## Cross-split similarity check
Each held-out message against its nearest neighbour in the other split.

| Pair | Max cosine | Median cosine | Cosine >= 0.6 | Cosine >= 0.5 | Max word Jaccard | Jaccard >= 0.6 | Jaccard >= 0.7 |
|---|---|---|---|---|---|---|---|
| val vs train | 0.597 | 0.374 | 0 | 102 | 0.750 | 3 | 2 |
| test vs train | 0.599 | 0.356 | 0 | 91 | 0.700 | 5 | 1 |
| test vs val | 0.600 (below 0.6 before rounding) | 0.242 | 0 | 23 | 0.667 | 2 | 0 |

- Zero cosine pairs at 0.6 or above is true by construction, so it checks the implementation, not the choice of measure.
- Word Jaccard (shared share of distinct words) was not used for grouping. At 0.7 or above it flags short ham messages that share a sentence frame, such as "I am on the way to ...".
- 7 deceptive messages in val and 8 in test have a train neighbour between 0.5 and 0.6.

### Payload overlap
Held-out messages sharing a value with the other split:

| Pair | Grouping extractor | Looser pattern: ham | Looser pattern: deceptive |
|---|---|---|---|
| val vs train | 0 | 1 | 5 |
| test vs train | 0 | 2 | 5 |
| test vs val | 0 | 1 | 3 |

The looser pattern takes any 5+ digits with loose separators and any "name . ending", including spaced ones. Every value it matched is an excluded domain, a money amount written with commas, or part of a PO box address (`114/14`, a sender identifier the grouping does not use). For comparison, on the upstream split the grouping extractor finds 78 deceptive validation and 82 deceptive test messages sharing a payload with train.

## Leakage risks
Mitigated:
- Exact, punctuation-only and template near-duplicates stay within one split.
- Every extracted phone number, short code and domain (outside the exclusions) stays within one split.
- Upstream split discarded.
- Token and length EDA used train only. Grouping necessarily looks at all messages, without using labels.

**Remaining:**
- **Correlated errors.** Held-out sets still contain groups of up to 20 messages. Report each metric per message and also group-weighted (weight 1 / group size, from the `group` column), and use grouped cross-validation within train for model choices.
- **Payloads the extractor misses:** numbers truncated or glued to other digits (two cases found where a held-out number is contained in a longer train digit run), PO box addresses, other spacing styles, obfuscated domains.
- Campaigns that are reworded below the threshold and use different payloads can span splits.
- **Source artifacts as shortcuts.** ml-modeler should treat `<#>` placeholders (206 ham, 1 deceptive), leftover backslash-quotes (80 ham, 10 deceptive) and pound signs (5 ham, 253 deceptive) as possible shortcuts: check how much a model relies on them, for example by comparing results with them removed. They come from how the sources were collected or typed and may not carry over to new messages. URLs (1 vs 192) and long digit runs (7 vs 1,002) are also strongly skewed; part of that is real signal.

## Other limitations
- Label noise: some near-identical messages carry both labels (one pair differs only in punctuation). Labels were left as published.
- Near-duplicates are kept, so repeated templates weigh more in per-message metrics.
- Old data: many messages show 2000s UK premium-rate scams. Current smishing differs.
- Narrow ham: largely Singapore and Indian English personal chat, with few legitimate business messages, so false-positive rates on bank or delivery notices are poorly measured.
- Some deceptive messages with Indian brands and digit-for-letter spellings appear to be rewrites of older templates (inferred from reading; no provenance field).
- Small held-out sets (126 and 122 deceptive): one error changes recall by about 0.8 points, and errors within one group are likely to come together.

## Naive baseline
Always predict the majority class (non-deceptive). Positive class: deceptive. PR-AUC is average precision.

| Split | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| val | 0.000 | 0.000 | 0.000 | 0.1921 |
| test | 0.000 | 0.000 | 0.000 | 0.1865 |

Precision is undefined with no positive predictions and is reported as 0.
