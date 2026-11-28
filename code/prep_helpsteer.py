"""Same-model temperature samples (HelpSteer; Wang et al. 2024, CC-BY-4.0, nvidia/HelpSteer).

One 43B model, up to four responses per prompt (temperature 1.0, top-p 0.8), each rated independently by a contractor.
We keep prompts that (i) have exactly four released responses, (ii) contain a reference text between the dataset's own
delimiters, at least 100 words long, and (iii) ask for a summary (the text outside the reference contains "summar").
label = 1 iff correctness >= 3, whose guideline text says "It contains no misleading information or hallucinations"
(a rating of 2 allows "minor hallucinations"). label4 = correctness == 4 (also nothing missing), for a robustness check.
The rating also covers missing information and following the instruction, so it is broader than faithfulness.
Responses are split at line breaks and then with Punkt; list markers are stripped, and lines ending with ":" (headings,
"Here is a summary:") and fragments of fewer than three words are dropped unless nothing else is left.
"""
import gzip, json, os, re, collections
import nltk
from nltk.tokenize import PunktTokenizer
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, OUT = os.path.join(ROOT, "data", "helpsteer"), os.path.join(ROOT, "data", "processed_helpsteer")
os.makedirs(OUT, exist_ok=True)
punkt = PunktTokenizer("english")
by = collections.OrderedDict()
for f in ("train", "validation"):
    for l in gzip.open(os.path.join(RAW, f + ".jsonl.gz"), "rt", encoding="utf8"):
        x = json.loads(l); by.setdefault(x["prompt"], []).append(x)
DELIM = [("<start of reference>", "<end of reference>"), ('"""', '"""'), ("###", "###"), ("Reference:", "Instruction:")]


def parse(p):
    for a, b in DELIM:
        i, j = p.find(a), p.rfind(b)
        if 0 <= i and j > i + len(a):
            return p[i + len(a):j].strip(), p[:i] + " " + p[j + len(b):]
    return None


def split(t):
    out, weak = [], []
    for line in t.split("\n"):
        line = re.sub(r"^\s*(?:[-*\u2022\u25cf\u25aa]+|\(?\d{1,2}[.)])\s*", "", line).strip()
        if not line:
            continue
        for s in punkt.tokenize(line):
            (weak if (s.endswith(":") or len(s.split()) < 3) else out).append(s)
    return out or weak or [t.strip() or "."]


rows, docs, pairs, idx, c = [], [], [], {}, collections.Counter()
for n, (p, xs) in enumerate(by.items()):
    q = parse(p)
    if q is None or len(xs) != 4 or len(q[0].split()) < 100 or not re.search("summar", q[1], re.I):
        c["skip"] += 1; continue
    did = f"helpsteer-{n}"
    docs.append(dict(doc_id=did, dataset="helpsteer", text=q[0]))
    for k, x in enumerate(xs):
        ids = []
        S = split(x["response"])
        for t in S:
            if (did, t) not in idx:
                idx[did, t] = f"h{len(idx):05d}"; pairs.append(dict(pair_id=idx[did, t], doc_id=did, text=t))
            ids.append(idx[did, t])
        rows.append(dict(uid=f"{did}-{k}", dataset="helpsteer", subset="helpsteer", doc_id=did, system=f"sample{k}", summary=x["response"],
                         sentences=S, sent_labels=None, label=int(x["correctness"] >= 3), label4=int(x["correctness"] == 4),
                         correctness=x["correctness"], pair_ids=ids))
for name, it in (("docs", docs), ("summaries", rows), ("pairs", pairs)):
    with open(os.path.join(OUT, name + ".jsonl"), "w", encoding="utf8") as f:
        for x in it:
            f.write(json.dumps(x) + "\n")
print(len(docs), "docs", len(rows), "summaries", len(pairs), "pairs", sum(len(p["text"].split()) for p in pairs) / len(pairs), sum(r["label"] for r in rows) / len(rows))

import hashlib, sys
_ids = os.path.join(ROOT, "data", "pair_ids", "processed_helpsteer.csv")
if os.path.exists(_ids):
    _m = dict(l.strip().split(",") for l in list(open(_ids))[1:])
    _ok = len(_m) == len(pairs) and all(_m.get(hashlib.sha1((p["doc_id"] + "\t" + p["text"]).encode("utf8")).hexdigest()[:20]) == p["pair_id"] for p in pairs)
    print("all sentence ids match the released scores" if _ok else "WARNING: sentence ids differ from the released scores; check the NLTK version and the raw files", file=sys.stdout if _ok else sys.stderr)
