"""Build a unified table of (document, candidate summary, sentence) units with human labels.

Outputs (in data/processed/):
  docs.jsonl       {doc_id, dataset, text}
  summaries.jsonl  {uid, dataset, subset, doc_id, system, summary, sentences, sent_labels, label, score_cont}
                   label = 1 if the summary is judged fully faithful by humans, else 0
                   sent_labels[i] = 1 if sentence i is faithful (None when no sentence labels exist)
  pairs.jsonl      unique {pair_id, doc_id, text} items to be scored by detectors (one per summary sentence)

Label definitions (documented in the paper):
  FRANK     sentence unfaithful iff >= 2 of 3 annotators mark any error category other than NoE;
            summary faithful iff all its sentences are faithful.
  RAGTruth  sentence unfaithful iff it overlaps any annotated hallucination span (all four span types);
            summary faithful iff it has no annotated span.
  SummEval  summary faithful iff the mean expert consistency score is 5 (all three experts gave 5);
            no sentence labels.
"""
import hashlib, json, os, re, sys, collections
import pandas as pd
import nltk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data")
OUT = os.path.join(RAW, "processed")
os.makedirs(OUT, exist_ok=True)
for pkg in ["punkt", "punkt_tab"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

docs, summaries = {}, []


def add_doc(doc_id, dataset, text):
    if doc_id in docs:
        assert docs[doc_id]["text"] == text, f"doc text mismatch for {doc_id}"
    else:
        docs[doc_id] = {"doc_id": doc_id, "dataset": dataset, "text": text}


# ---------------------------------------------------------------- FRANK
frank = json.load(open(os.path.join(RAW, "frank_human_annotations_sentence.json"), encoding="utf8"))
frank_summ = {(x["hash"], x["model_name"]): x for x in json.load(open(os.path.join(RAW, "frank_human_annotations.json"), encoding="utf8"))}
CNNDM_MODELS = {"bart", "bert_sum", "bus", "pgn", "s2s"}
agree_with_official = collections.Counter()
for x in frank:
    subset = "cnndm" if x["model_name"] in CNNDM_MODELS else "xsum"
    doc_id = f"frank-{x['hash']}"
    add_doc(doc_id, "frank", x["article"])
    sents, labs = [], []
    for s, ann in zip(x["summary_sentences"], x["summary_sentences_annotations"]):
        n_err = sum(1 for a, cats in ann.items() if any(c != "NoE" for c in cats))
        sents.append(s)
        labs.append(0 if n_err >= 2 else 1)
    label = int(all(labs))
    off = frank_summ.get((x["hash"], x["model_name"]))
    if off is not None:
        agree_with_official[(label, int(off["Factuality"] == 1.0))] += 1
    summaries.append({
        "uid": f"frank-{x['hash']}-{x['model_name']}", "dataset": "frank", "subset": subset,
        "doc_id": doc_id, "system": x["model_name"], "summary": x["summary"],
        "sentences": sents, "sent_labels": labs, "label": label, "score_cont": None,
    })
print("FRANK: derived label vs official Factuality==1.0:", dict(agree_with_official))

# ---------------------------------------------------------------- RAGTruth (summarization task only)
src = {}
for line in open(os.path.join(RAW, "ragtruth_source_info.jsonl"), encoding="utf8"):
    d = json.loads(line)
    src[d["source_id"]] = d
from nltk.tokenize import PunktTokenizer
punkt = PunktTokenizer("english")  # the trained English model (an untrained one splits after "U.S.", "Dr.", ...)
n_resp = 0
for line in open(os.path.join(RAW, "ragtruth_response.jsonl"), encoding="utf8"):
    r = json.loads(line)
    s = src[r["source_id"]]
    if s["task_type"] != "Summary":
        continue
    n_resp += 1
    doc_id = f"ragtruth-{r['source_id']}"
    add_doc(doc_id, "ragtruth", s["source_info"])
    text = r["response"]
    spans = [(l["start"], l["end"]) for l in r["labels"]]
    sents, labs = [], []
    for (a, b) in punkt.span_tokenize(text):
        sent = text[a:b].strip()
        if not sent:
            continue
        bad = any(not (e <= a or st >= b) for (st, e) in spans)
        sents.append(sent)
        labs.append(0 if bad else 1)
    if not sents:
        continue
    # every annotated span must be covered by some sentence
    summaries.append({
        "uid": f"ragtruth-{r['id']}", "dataset": "ragtruth",
        "subset": "ragtruth-" + ("cnndm" if s["source"] == "CNN/DM" else re.sub(r"\W+", "", s["source"].lower())),
        "doc_id": doc_id, "system": r["model"], "summary": text,
        "sentences": sents, "sent_labels": labs, "label": int(len(spans) == 0), "score_cont": None,
        "split": r["split"],
        "span_types": [l["label_type"] for l in r["labels"]],
        "implicit_true": [bool(l.get("implicit_true")) for l in r["labels"]],
    })
    if len(spans) > 0 and all(labs):
        print("WARNING: spans not mapped to a sentence", r["id"], file=sys.stderr)
print("RAGTruth summary responses:", n_resp)

# ---------------------------------------------------------------- SummEval
se = pd.read_parquet(os.path.join(RAW, "summeval.parquet"))
for _, row in se.iterrows():
    doc_id = f"summeval-{row['id']}"
    add_doc(doc_id, "summeval", row["text"])
    for k, (summ, cons) in enumerate(zip(row["machine_summaries"], row["consistency"])):
        sents = [t for t in nltk.sent_tokenize(summ) if t.strip()]
        if not sents:
            sents = [summ]
        summaries.append({
            "uid": f"summeval-{row['id']}-{k}", "dataset": "summeval", "subset": "cnndm",
            "doc_id": doc_id, "system": f"sys{k:02d}", "summary": summ,
            "sentences": sents, "sent_labels": None, "label": int(abs(float(cons) - 5.0) < 1e-6),
            "score_cont": float(cons),
        })

# ---------------------------------------------------------------- pairs to score
pairs, pair_index = [], {}
# use the ids of the released scores (data/pair_ids/processed.csv; key = hash of document id and sentence)
pair_key = lambda doc_id, text: hashlib.sha1((doc_id + "\t" + text).encode("utf8")).hexdigest()[:20]
_ids = os.path.join(RAW, "pair_ids", "processed.csv")
prev = {}
if os.path.exists(_ids):
    prev = dict(l.strip().split(",") for l in list(open(_ids))[1:])
_next = max([int(v[1:]) for v in prev.values()], default=-1) + 1
n_new = 0
for s in summaries:
    ids = []
    for sent in s["sentences"]:
        key = (s["doc_id"], sent)
        if key not in pair_index:
            k = pair_key(*key)
            if k in prev:
                pair_index[key] = prev[k]
            else:
                pair_index[key] = f"p{_next:06d}"; _next += 1; n_new += 1
            pairs.append({"pair_id": pair_index[key], "doc_id": s["doc_id"], "text": sent})
        ids.append(pair_index[key])
    s["pair_ids"] = ids

with open(os.path.join(OUT, "docs.jsonl"), "w", encoding="utf8") as f:
    for d in docs.values():
        f.write(json.dumps(d) + "\n")
with open(os.path.join(OUT, "summaries.jsonl"), "w", encoding="utf8") as f:
    for s in summaries:
        f.write(json.dumps(s) + "\n")
with open(os.path.join(OUT, "pairs.jsonl"), "w", encoding="utf8") as f:
    for p in pairs:
        f.write(json.dumps(p) + "\n")

if prev and (n_new or len(pairs) != len(prev)):
    print(f"WARNING: {n_new} sentences have no released score and {len(prev) - len(pairs) + n_new} released ids are unused; "
          "check the NLTK version and the raw files (python code/download_data.py --verify)", file=sys.stderr)
else:
    print("all sentence ids match the released scores" if prev else "no released ids found; new ids assigned")

# ---------------------------------------------------------------- stats
df = pd.DataFrame(summaries)
print(df.groupby(["dataset", "subset"]).agg(n=("uid", "size"), docs=("doc_id", "nunique"), faithful=("label", "mean")))
df["n_sent"] = df.sentences.map(len)
print(df.groupby("dataset").n_sent.describe())
for ds in ["frank", "ragtruth"]:
    sl = [l for ls in df[df.dataset == ds].sent_labels for l in ls]
    print(ds, "sentences", len(sl), "faithful sentence rate", sum(sl) / len(sl))
print("docs", len(docs), "pairs", len(pairs))
dl = pd.Series({k: len(v["text"].split()) for k, v in docs.items()})
print("doc words by dataset:")
print(dl.groupby(dl.index.str.split("-").str[0]).describe())
