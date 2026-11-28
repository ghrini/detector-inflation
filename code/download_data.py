"""Download the raw benchmark files (about 110 MB, plus 65 MB of CNN/DM parquet used once) and check their SHA-256.

  python code/download_data.py            download what is missing into data/ and verify it
  python code/download_data.py --verify   check the files already in data/
  python code/download_data.py --remote   check that the sources still serve the same bytes (nothing is saved)

We do not redistribute these datasets. Licences: FRANK, RAGTruth and SummEval MIT; Falke et al. (2019) CC BY-SA 4.0;
HelpSteer CC BY 4.0. Sources are pinned to a commit where the host allows it.
Only the Python standard library is needed, except for the Falke articles (pandas and pyarrow).
"""
import hashlib, io, json, os, sys, urllib.request, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
FRANK = "https://raw.githubusercontent.com/artidoro/frank/80a88fb12cc0bfc17ff6ee2c5ebb0c4f4dd8a5f4/data/"
RAGT = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/c103204b9ce28d6bbad859304bf30de72b8ed8fe/dataset/"
HF = "https://huggingface.co/datasets/"
CNNDM = HF + "abisee/cnn_dailymail/resolve/96df5e686bee6baa90b8bee7c28b81fa3fa6223d/3.0.0/"
HELP = HF + "nvidia/HelpSteer/resolve/3ca5d59c1bc1080af195b4254e7407db60b6f450/"
FILES = [  # (path under data/, url, sha256)
    ("frank_human_annotations.json", FRANK + "human_annotations.json", "7be2dfd49ad2f2582ab28578cce1dbf256fd46415a0f902a472421bca6fe31d2"),
    ("frank_human_annotations_sentence.json", FRANK + "human_annotations_sentence.json", "a17c6fb1f66b14e3f2d2c11fa9037839a34fa6c3f4ac3932c1da6a4771ec111f"),
    ("ragtruth_response.jsonl", RAGT + "response.jsonl", "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073"),
    ("ragtruth_source_info.jsonl", RAGT + "source_info.jsonl", "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b"),
    ("summeval.parquet", HF + "mteb/summeval/resolve/bfc121155064afa2d81b5505682ffc0d96f4334c/data/test-00000-of-00001-35901af5f6649399.parquet",
     "7ff6f3f4d044223bd6922c5434d27bf28473950346fcfc2a3b7352c19163690e"),
    ("helpsteer/train.jsonl.gz", HELP + "train.jsonl.gz", "f0fa6f240622691ee2f2e9777f7d3dacf1b9f035223e6edf611dd4278a5cf519"),
    ("helpsteer/validation.jsonl.gz", HELP + "validation.jsonl.gz", "5dd705a443e4973a37d4e384271dc325e329f34966ddc3dbd06cd459ebad947e"),
    # tudatalib.ulb.tu-darmstadt.de, summary-correctness-v1.0.zip
    ("falke2019/summary-correctness-v1.0.zip", "https://tudatalib.ulb.tu-darmstadt.de/server/api/core/bitstreams/e82711b0-549e-4d39-9594-ef04876fcf19/content",
     "9cbcae866faad48a208b798864d289708e1a8f0ff67bfca8dbc0089370e33140"),
]
PARQUET = [  # only used to look up the articles of the Falke et al. summaries
    ("validation", CNNDM + "validation-00000-of-00001.parquet", "65a5ccce932b08f050114ce6e3c39355d563fa24f194052bb2f27d1c6c499c91"),
    ("test", CNNDM + "test-00000-of-00001.parquet", "04e322d2634a96dba76bf9a6294fbbe48e0b36abeae43f13d86ba2c3bebffe4e"),
]
FALKE_JSON = ["val_reranking.json", "test_chen18_org.json", "test_chen18_reranked.json"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stream(url, sink=None):
    """Read url in chunks, optionally writing to sink; return the sha256 of the bytes."""
    h = hashlib.sha256()
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=120) as r:
        for b in iter(lambda: r.read(1 << 20), b""):
            h.update(b)
            if sink is not None:
                sink.write(b)
    return h.hexdigest()


def fetch(url, want):
    buf = io.BytesIO()
    got = stream(url, buf)
    if got != want:
        sys.exit(f"hash mismatch for {url}\n  expected {want}\n  got      {got}")
    return buf.getvalue()


def build_articles(path, read):
    """articles.jsonl: {id, article} for every article with Falke et al. judgements; read(split) gives parquet bytes."""
    import pandas as pd
    d = os.path.join(DATA, "falke2019")
    need = {"validation": set(json.load(open(os.path.join(d, "val_reranking.json"), encoding="utf8"))),
            "test": set(json.load(open(os.path.join(d, "test_chen18_org.json"), encoding="utf8")))}
    n = 0
    with open(path, "w", encoding="utf8", newline="\n") as f:
        for split, ids in need.items():
            t = pd.read_parquet(io.BytesIO(read(split)), columns=["id", "article"])
            t = t[t.id.isin(ids)].drop_duplicates("id").sort_values("id")
            assert len(t) == len(ids), (split, len(t), len(ids))
            for i, a in zip(t.id, t.article):
                f.write(json.dumps({"id": i, "article": a}) + "\n"); n += 1
    print(f"built falke2019/articles.jsonl ({n} articles)")


def main(mode):
    bad = 0
    if mode == "--remote":
        for name, url, want in FILES + [(f"cnn_dailymail {s}", u, w) for s, u, w in PARQUET]:
            try:
                got = stream(url)
            except Exception as e:
                got = f"{type(e).__name__}: {e}"
            bad += got != want
            print("ok  " if got == want else "FAIL", name, "" if got == want else got, flush=True)
        sys.exit(int(bad > 0))
    for name, url, want in FILES:
        p = os.path.join(DATA, name)
        if not os.path.exists(p) and mode != "--verify":
            os.makedirs(os.path.dirname(p), exist_ok=True)
            print("downloading", name, flush=True)
            data = fetch(url, want)
            with open(p + ".tmp", "wb") as f:
                f.write(data)
            os.replace(p + ".tmp", p)
        ok = os.path.exists(p) and sha(p) == want
        bad += not ok
        print("ok  " if ok else ("FAIL" if os.path.exists(p) else "MISSING"), name, flush=True)
    d = os.path.join(DATA, "falke2019")
    z = os.path.join(d, "summary-correctness-v1.0.zip")
    if mode != "--verify" and not bad:
        with zipfile.ZipFile(z) as zf:
            for m in FALKE_JSON:
                if not os.path.exists(os.path.join(d, m)):
                    with open(os.path.join(d, m), "wb") as f:
                        f.write(zf.read(m))
        if not os.path.exists(os.path.join(d, "articles.jsonl")):
            src = {s: (u, w) for s, u, w in PARQUET}
            print("downloading cnn_dailymail (validation and test; not kept)", flush=True)
            build_articles(os.path.join(d, "articles.jsonl"), lambda s: fetch(*src[s]))
    for m in FALKE_JSON + ["articles.jsonl"]:
        if not os.path.exists(os.path.join(d, m)):
            bad += 1; print("MISSING", "falke2019/" + m)
    sys.exit(int(bad > 0))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
