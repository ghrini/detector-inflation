"""Same-model candidates (Falke et al. 2019, "Ranking Generated Summaries by Correctness", CC-BY-SA 4.0).

val : 107 CNN/DM validation articles x 5 summaries sampled from one model's beam of 100 (FAS, Chen & Bansal 2018),
      crowd sentence labels merged with MACE. The release keeps only articles whose five summaries include
      at least one correct and one incorrect one (107 of 200).
test: 100 CNN/DM test articles x 2 summaries of the same model (first beam hypothesis and the one an ESIM
      reranker put first); not filtered by label. Articles whose two summaries are identical stay in (gain 0).
Articles come from CNN/DM 3.0.0 (abisee/cnn_dailymail), matched by id. Output: data/processed_falke/
A sentence labelled "Unclear" would count as faithful (as in the release, where a summary is incorrect iff a sentence is Incorrect).
"""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, OUT = os.path.join(ROOT, "data", "falke2019"), os.path.join(ROOT, "data", "processed_falke")
os.makedirs(OUT, exist_ok=True)
art = {r["id"]: r["article"] for r in map(json.loads, open(os.path.join(RAW, "articles.jsonl"), encoding="utf8"))}
J = lambda f: json.load(open(os.path.join(RAW, f + ".json"), encoding="utf8"))
rows, docs, pairs, idx = [], {}, [], {}


def add(subset, doc, system, h):
    did = f"falke-{subset}-{doc}"
    docs[did] = art[doc]
    ss = [h["sents"][k] for k in sorted(h["sents"], key=int)]
    sents = [s["text"] for s in ss]
    labs = [int(s["label"] != "Incorrect") for s in ss]
    assert (h["label"] == "Correct") == all(labs), (did, system, h["label"], labs)
    ids = []
    for t in sents:
        if (did, t) not in idx:
            idx[did, t] = f"f{len(idx):05d}"
            pairs.append(dict(pair_id=idx[did, t], doc_id=did, text=t))
        ids.append(idx[did, t])
    rows.append(dict(uid=f"{did}-{system}", dataset="falke", subset=subset, doc_id=did, system=system,
                     summary=" ".join(sents), sentences=sents, sent_labels=labs, label=int(all(labs)), pair_ids=ids))


for doc, hyps in J("val_reranking").items():
    for k, h in hyps.items():
        add("val", doc, f"beam{int(k):02d}", h)
o, r = J("test_chen18_org"), J("test_chen18_reranked")
assert set(o) == set(r)
for doc in o:
    add("test", doc, "first", o[doc]); add("test", doc, "reranked", r[doc])
for name, it in (("docs", [dict(doc_id=k, dataset="falke", text=v) for k, v in docs.items()]), ("summaries", rows), ("pairs", pairs)):
    with open(os.path.join(OUT, name + ".jsonl"), "w", encoding="utf8") as f:
        for x in it:
            f.write(json.dumps(x) + "\n")
print(len(docs), "docs", len(rows), "summaries", len(pairs), "pairs")

import hashlib, sys
_ids = os.path.join(ROOT, "data", "pair_ids", "processed_falke.csv")
if os.path.exists(_ids):
    _m = dict(l.strip().split(",") for l in list(open(_ids))[1:])
    _ok = len(_m) == len(pairs) and all(_m.get(hashlib.sha1((p["doc_id"] + "\t" + p["text"]).encode("utf8")).hexdigest()[:20]) == p["pair_id"] for p in pairs)
    print("all sentence ids match the released scores" if _ok else "WARNING: sentence ids differ from the released scores; check the NLTK version and the raw files", file=sys.stdout if _ok else sys.stderr)
