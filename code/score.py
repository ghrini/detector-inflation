"""Score every (document, summary sentence) pair with a factual-consistency detector.

Each detector follows its authors' reference inference code (chunking, input format, label index):
  mc_roberta  MiniCheck-RoBERTa-Large   400-token chunks, doc </s> claim, max over chunks (Tang et al. 2024)
  mc_deberta  MiniCheck-DeBERTa-v3-Large 400-token chunks, max over chunks
  mc_ft5      MiniCheck-Flan-T5-Large    500-word chunks, "predict: " prefix, P(token 209) vs P(token 3)
  factcg      FactCG-DeBERTa-v3-Large    550 nltk-token chunks, instruction template, max over chunks (Lei et al. 2025)
  alignscore  AlignScore-large           ~350-word chunks, 3-way head P(aligned), max over chunks (Zha et al. 2023)
  summac_zs   SummaC-ZS re-implementation, VitaminC ALBERT-xlarge, sentence-level image,
              max_doc P(ent) - max_doc P(con) (Laban et al. 2022)
  qwen_judge  Qwen2.5-3B-Instruct (or 7B with QWEN_CKPT) zero-shot, MiniCheck prompt, P(Yes)/(P(Yes)+P(No)) on the first token
Output: results/scores/<detector>.parquet with columns pair_id, score (higher = more supported).
"""
import argparse, json, math, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.environ.get("PROC_DIR") or os.path.join(ROOT, "data", "processed")
OUTD = os.environ.get("SCORE_DIR") or os.path.join(ROOT, "results", "scores")
os.makedirs(OUTD, exist_ok=True)
DEV = "cuda"
import contextlib
AMP = os.environ.get("AMP", "bf16")


def amp():
    """bf16 autocast for encoder detectors (validated against fp32 on a 200-pair sample; see results/amp_check.txt)."""
    return torch.autocast("cuda", dtype=torch.bfloat16) if AMP == "bf16" else contextlib.nullcontext()
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# The GPU is shared with other workloads: cap this process's allocation (fraction of total memory).
if os.environ.get("MEMFRAC"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["MEMFRAC"]))


# exact Hugging Face revisions used in the paper
REV = {
    "lytang/MiniCheck-RoBERTa-Large": "74c8919647e61ed0f71bc177d94f10930f090068",
    "lytang/MiniCheck-DeBERTa-v3-Large": "2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb",
    "lytang/MiniCheck-Flan-T5-Large": "96eafd01cee2d16cf81aaa2fb226b14f422a37b3",
    "yaxili96/FactCG-DeBERTa-v3-Large": "0430e3509dbd28d2dff7a117c0eae25359ff3e80",
    "yzha/AlignScore": "8509e78d25bb914939fc585c626500c9b2944249",
    "roberta-large": "722cf37b1afa9454edce342e7895e588b6ff1d59",
    "tals/albert-xlarge-vitaminc-mnli": "3082ba54344bd9ddada2be1c5e9b4131721d2a5d",
    "Qwen/Qwen2.5-3B-Instruct": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
}
for _pkg in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)


def load():
    docs = {json.loads(l)["doc_id"]: json.loads(l)["text"] for l in open(os.path.join(PROC, "docs.jsonl"), encoding="utf8")}
    pairs = [json.loads(l) for l in open(os.path.join(PROC, "pairs.jsonl"), encoding="utf8")]
    return docs, pairs


def sent_tokenize_with_newlines(text):
    out = []
    for block in text.split("\n"):
        out.extend(sent_tokenize(block))
        out.append("\n")
    return out[:-1]


def oom_safe(fn, batch, tries=0):
    """Run fn(batch); on CUDA OOM split the batch in halves. At size 1, first lift this process's own memory cap
    (a single very long input can exceed it), then wait for memory to be freed by other jobs instead of crashing."""
    try:
        return fn(batch)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(batch) > 1:
            h = len(batch) // 2
            return oom_safe(fn, batch[:h]) + oom_safe(fn, batch[h:])
        if os.environ.get("MEMFRAC") and tries == 0:
            torch.cuda.set_per_process_memory_fraction(min(1.0, float(os.environ["MEMFRAC"]) + 0.15))
            try:
                return oom_safe(fn, batch, tries=1)
            finally:
                torch.cuda.set_per_process_memory_fraction(float(os.environ["MEMFRAC"]))
                torch.cuda.empty_cache()
        print(f"OOM at batch size 1 (try {tries}); waiting for GPU memory", flush=True)
        time.sleep(30)
        return oom_safe(fn, batch, tries=tries + 1)


def run_items(items, fn, batch_size, desc):
    """items: list of (key, *inputs) ; fn(batch) -> list of floats. Items sorted by length for efficiency.
    Partial results are checkpointed so an interrupted run resumes where it stopped."""
    import pickle
    order = sorted(range(len(items)), key=lambda i: len(items[i][1]) + len(items[i][2]))
    ck = os.path.join(OUTD, f"_partial_{desc}_{len(items)}.pkl")
    res = [None] * len(items)
    start = 0
    if os.path.exists(ck):
        start, saved = pickle.load(open(ck, "rb"))
        for i, o in saved.items():
            res[i] = o
        print(f"[{desc}] resuming at batch offset {start}", flush=True)
    for n, s in enumerate(tqdm(range(start, len(order), batch_size), desc=desc, mininterval=30)):
        idx = order[s:s + batch_size]
        out = oom_safe(fn, [items[i] for i in idx])
        for i, o in zip(idx, out):
            res[i] = o
        if n % 300 == 299:
            pickle.dump((s + batch_size, {i: r for i, r in enumerate(res) if r is not None}), open(ck + ".tmp", "wb"))
            os.replace(ck + ".tmp", ck)
    if os.path.exists(ck):
        os.remove(ck)
    return res


def aggregate_max(pairs, chunk_lists, probs_flat):
    scores, k = {}, 0
    for p, chunks in zip(pairs, chunk_lists):
        n = len(chunks)
        scores[p["pair_id"]] = float(np.max(probs_flat[k:k + n]))
        k += n
    return scores


# ------------------------------------------------------------------ MiniCheck encoders
def minicheck_encoder(name, docs, pairs, bs):
    from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification
    ckpt = {"mc_roberta": "lytang/MiniCheck-RoBERTa-Large", "mc_deberta": "lytang/MiniCheck-DeBERTa-v3-Large"}[name]
    max_len = {"mc_roberta": 512, "mc_deberta": 2048}[name]
    cfg = AutoConfig.from_pretrained(ckpt, revision=REV.get(ckpt), num_labels=2, finetuning_task="text-classification")
    cfg.problem_type = "single_label_classification"
    tok = AutoTokenizer.from_pretrained(ckpt, revision=REV.get(ckpt), use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, revision=REV.get(ckpt), config=cfg).to(DEV).eval()
    chunk_size = 400
    doc_chunks = {}
    for d, text in docs.items():
        sents = sent_tokenize_with_newlines(text) or [""]
        chunks, cur, cnt = [], [], 0
        for s in sents:
            n = len(tok(s, padding=False, add_special_tokens=False, max_length=max_len, truncation=True)["input_ids"])
            if cnt + n > chunk_size:
                chunks.append(" ".join(cur)); cur, cnt = [s], n
            else:
                cur.append(s); cnt += n
        if cur:
            chunks.append(" ".join(cur))
        chunks = [c.replace(" \n ", "\n").strip() for c in chunks]
        doc_chunks[d] = [c for c in chunks if c] or [""]
    items, chunk_lists = [], []
    for p in pairs:
        cl = doc_chunks[p["doc_id"]]
        chunk_lists.append(cl)
        for c in cl:
            items.append((p["pair_id"], c, p["text"]))

    def fn(batch):
        texts = [tok.eos_token.join([c, h]) for _, c, h in batch]
        enc = tok(texts, max_length=max_len, truncation=True, padding=True, return_tensors="pt").to(DEV)
        with torch.no_grad(), amp():
            pr = F.softmax(model(**enc).logits.float(), dim=1)[:, 1]
        return pr.cpu().tolist()

    probs = np.array(run_items(items, fn, bs, name))
    return aggregate_max(pairs, chunk_lists, probs)


def minicheck_ft5(docs, pairs, bs):
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    ckpt = "lytang/MiniCheck-Flan-T5-Large"
    tok = AutoTokenizer.from_pretrained(ckpt, revision=REV.get(ckpt))
    model = AutoModelForSeq2SeqLM.from_pretrained(ckpt, revision=REV.get(ckpt)).to(DEV).eval()
    chunk_size = 500
    doc_chunks = {}
    for d, text in docs.items():
        sents = sent_tokenize_with_newlines(text) or [""]
        chunks, cur, cnt = [], [], 0
        for s in sents:
            n = len(s.split())
            if cnt + n > chunk_size:
                chunks.append(" ".join(cur)); cur, cnt = [s], n
            else:
                cur.append(s); cnt += n
        if cur:
            chunks.append(" ".join(cur))
        chunks = [c.replace(" \n ", "\n").strip() for c in chunks]
        doc_chunks[d] = [c for c in chunks if c] or [""]
    items, chunk_lists = [], []
    for p in pairs:
        cl = doc_chunks[p["doc_id"]]
        chunk_lists.append(cl)
        for c in cl:
            items.append((p["pair_id"], c, p["text"]))

    def fn(batch):
        texts = ["predict: " + tok.eos_token.join([c, h]) for _, c, h in batch]
        enc = tok(texts, max_length=2048, truncation=True, padding=True, return_tensors="pt").to(DEV)
        dec = torch.zeros((enc["input_ids"].size(0), 1), dtype=torch.long, device=DEV)
        with torch.no_grad(), amp():
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], decoder_input_ids=dec).logits.squeeze(1)
            pr = F.softmax(logits[:, torch.tensor([3, 209])].float(), dim=-1)[:, 1]
        return pr.cpu().tolist()

    probs = np.array(run_items(items, fn, bs, "mc_ft5"))
    return aggregate_max(pairs, chunk_lists, probs)


# ------------------------------------------------------------------ FactCG
FACTCG_TEMPLATE = "{text_a}\n\nChoose your answer: based on the paragraph above can we conclude that \"{text_b}\"?\n\nOPTIONS:\n- Yes\n- No\nI think the answer is "


def factcg(docs, pairs, bs):
    from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification
    ckpt = "yaxili96/FactCG-DeBERTa-v3-Large"
    cfg = AutoConfig.from_pretrained(ckpt, revision=REV.get(ckpt), num_labels=2, finetuning_task="text-classification")
    cfg.problem_type = "single_label_classification"
    tok = AutoTokenizer.from_pretrained(ckpt, revision=REV.get(ckpt), use_fast=True)
    tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, revision=REV.get(ckpt), config=cfg).to(DEV).eval()
    doc_chunks = {}
    for d, text in docs.items():
        # reference: split_into_sentences + greedy packing to <= 550 nltk word tokens, joined by "\n"
        chunks, chunk, size = [], "", 0
        for s in sent_tokenize(text):
            n = len(word_tokenize(s))
            if size + n <= 550:
                chunk = "\n".join([chunk, s]).strip("\n"); size += n
            else:
                chunks.append(chunk.strip("\n")); chunk, size = s, n
        if size > 0:
            chunks.append(chunk.replace(" \n ", "\n").strip("\n").strip())
        doc_chunks[d] = chunks or [""]
    items, chunk_lists = [], []
    for p in pairs:
        cl = doc_chunks[p["doc_id"]]
        chunk_lists.append(cl)
        for c in cl:
            items.append((p["pair_id"], c, p["text"]))

    def fn(batch):
        texts = [FACTCG_TEMPLATE.format(text_a=c, text_b=h) for _, c, h in batch]
        enc = tok(texts, max_length=2048, truncation=True, padding="longest", return_tensors="pt").to(DEV)
        with torch.no_grad(), amp():
            pr = F.softmax(model(**enc).logits.float(), dim=-1)[:, 1]
        return pr.cpu().tolist()

    probs = np.array(run_items(items, fn, bs, "factcg"))
    return aggregate_max(pairs, chunk_lists, probs)


# ------------------------------------------------------------------ AlignScore
class AlignHead(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import RobertaModel, AutoConfig
        self.base_model = RobertaModel(AutoConfig.from_pretrained("roberta-large", revision=REV["roberta-large"]))
        h = self.base_model.config.hidden_size
        self.bin_layer = nn.Linear(h, 2)
        self.tri_layer = nn.Linear(h, 3)
        self.reg_layer = nn.Linear(h, 1)

    def forward(self, **enc):
        out = self.base_model(**enc)
        return self.tri_layer(out.pooler_output)


def alignscore(docs, pairs, bs):
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    path = hf_hub_download("yzha/AlignScore", "AlignScore-large.ckpt", revision=REV["yzha/AlignScore"])
    sd = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    model = AlignHead()
    keep = {k: v for k, v in sd.items() if k.split(".")[0] in ("base_model", "bin_layer", "tri_layer", "reg_layer")}
    missing, unexpected = model.load_state_dict(keep, strict=False)
    missing = [m for m in missing if "position_ids" not in m]
    assert not missing, f"AlignScore missing keys: {missing[:5]}"
    print("AlignScore unexpected keys:", unexpected[:5])
    model = model.to(DEV).eval()
    tok = AutoTokenizer.from_pretrained("roberta-large", revision=REV["roberta-large"])
    doc_chunks = {}
    for d, text in docs.items():
        sents = sent_tokenize(text) or [""]
        n_chunk = len(text.strip().split()) // 350 + 1
        n_chunk = max(len(sents) // n_chunk, 1)
        doc_chunks[d] = [" ".join(sents[i:i + n_chunk]) for i in range(0, len(sents), n_chunk)]
    items, chunk_lists = [], []
    for p in pairs:
        cl = doc_chunks[p["doc_id"]]
        chunk_lists.append(cl)
        for c in cl:
            items.append((p["pair_id"], c, p["text"]))

    def fn(batch):
        enc = tok([c for _, c, _ in batch], [h for _, _, h in batch], truncation="only_first", padding=True,
                  max_length=512, return_tensors="pt").to(DEV)
        with torch.no_grad(), amp():
            pr = F.softmax(model(**enc).float(), dim=-1)[:, 0]
        return pr.cpu().tolist()

    probs = np.array(run_items(items, fn, bs, "alignscore"))
    return aggregate_max(pairs, chunk_lists, probs)


# ------------------------------------------------------------------ SummaC-ZS (re-implementation)
def summac_zs(docs, pairs, bs):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    ckpt = "tals/albert-xlarge-vitaminc-mnli"
    tok = AutoTokenizer.from_pretrained(ckpt, revision=REV.get(ckpt))
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, revision=REV.get(ckpt)).to(DEV).eval()
    lab = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    print("SummaC NLI labels:", model.config.id2label)
    ent = [i for n, i in lab.items() if n.startswith("entail") or n == "supports"][0]
    con = [i for n, i in lab.items() if n.startswith("contra") or n == "refutes"][0]
    doc_sents = {}
    for d, text in docs.items():
        ss = [s for s in sent_tokenize(text) if len(s.strip()) > 10]
        doc_sents[d] = ss or [text]
    items, chunk_lists = [], []
    for p in pairs:
        cl = doc_sents[p["doc_id"]]
        chunk_lists.append(cl)
        for c in cl:
            items.append((p["pair_id"], c, p["text"]))

    # ALBERT needs segment ids; transformers 5 tokenizers omit token_type_ids unless asked
    def fn(batch):
        enc = tok([c for _, c, _ in batch], [h for _, _, h in batch], truncation=True, padding=True,
                  max_length=512, return_token_type_ids=True, return_tensors="pt").to(DEV)
        with torch.no_grad(), amp():
            pr = F.softmax(model(**enc).logits.float(), dim=-1)
        return [(a, b) for a, b in zip(pr[:, ent].cpu().tolist(), pr[:, con].cpu().tolist())]

    probs = run_items(items, fn, bs, "summac_zs")
    scores, k = {}, 0
    for p, cl in zip(pairs, chunk_lists):
        n = len(cl)
        blk = np.array(probs[k:k + n]); k += n
        scores[p["pair_id"]] = float(blk[:, 0].max() - blk[:, 1].max())
    return scores


# ------------------------------------------------------------------ LLM judge
SYSTEM_PROMPT = ("Determine whether the provided claim is consistent with the corresponding document. Consistency in this "
                 "context implies that all information presented in the claim is substantiated by the document. If not, it "
                 "should be considered inconsistent. Please assess the claim's consistency with the document by responding "
                 "with either \"Yes\" or \"No\".")


def qwen_judge(docs, pairs, bs, ckpt="Qwen/Qwen2.5-7B-Instruct"):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(ckpt, revision=REV.get(ckpt))
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(ckpt, revision=REV.get(ckpt), dtype=torch.bfloat16).to(DEV).eval()
    yes = [tok.encode(w, add_special_tokens=False) for w in ["Yes", "yes"]]
    no = [tok.encode(w, add_special_tokens=False) for w in ["No", "no"]]
    yes = [t[0] for t in yes if len(t) == 1]; no = [t[0] for t in no if len(t) == 1]
    print("yes ids", yes, "no ids", no)
    items = [(p["pair_id"], docs[p["doc_id"]], p["text"]) for p in pairs]

    def fn(batch):
        prompts = []
        for _, d, h in batch:
            msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Document: {d}\nClaim: {h}"}]
            prompts.append(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False))
        enc = tok(prompts, return_tensors="pt", padding=True).to(DEV)
        with torch.no_grad():
            logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
        lp = F.log_softmax(logits, dim=-1)
        py = torch.logsumexp(lp[:, yes], dim=-1)
        pn = torch.logsumexp(lp[:, no], dim=-1)
        return torch.sigmoid(py - pn).cpu().tolist()

    res = run_items(items, fn, bs, "qwen_judge")
    return {p["pair_id"]: float(r) for p, r in zip(pairs, res)}


BSM = float(os.environ.get("BSMULT", "1"))  # batch-size multiplier (memory-dependent; does not change scores)
def load_qwen(ckpt=None):
    ckpt = ckpt or os.environ.get("QWEN_CKPT", "Qwen/Qwen2.5-3B-Instruct")
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(ckpt, revision=REV.get(ckpt))
    q = os.environ.get("QWEN_QUANT", "nf4")
    kw = {"dtype": torch.bfloat16}
    if q == "nf4":  # 4-bit NF4 weights, bf16 compute (fits beside other jobs on a shared GPU)
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
        kw["device_map"] = {"": 0}
        model = AutoModelForCausalLM.from_pretrained(ckpt, revision=REV.get(ckpt), **kw).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(ckpt, revision=REV.get(ckpt), **kw).to(DEV).eval()
    yes = [t[0] for t in (tok.encode(w, add_special_tokens=False) for w in ["Yes", "yes"]) if len(t) == 1]
    no = [t[0] for t in (tok.encode(w, add_special_tokens=False) for w in ["No", "no"]) if len(t) == 1]
    return tok, model, yes, no


def qwen_split_prompt(tok, doc):
    """Chat prompt split into a document prefix (shared by all claims) and a claim suffix template."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Document: {doc}\nClaim: \x00CLAIM\x00"}]
    full = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    pre, post = full.split("\x00CLAIM\x00")
    assert pre.endswith("Claim: ")
    return pre[:-1], " {claim}" + post  # keep the space with the claim so BPE matches joint tokenisation


def qwen_judge_cached(docs, pairs, bs=32):
    """Same prompt and score as qwen_judge, but the document prefix is encoded once and its KV cache reused."""
    import copy
    tok, model, yes, no = load_qwen()
    print("yes ids", yes, "no ids", no)
    by_doc = {}
    for p in pairs:
        by_doc.setdefault(p["doc_id"], []).append(p)
    scores = {}
    budget = int(os.environ.get("KV_TOKEN_BUDGET", "24000"))  # max cached-prefix tokens replicated per batch

    def encode_prefix(pre_ids):
        # base model only: the prefix needs its key-value cache, not vocabulary logits for every token
        with torch.no_grad():
            return model.model(input_ids=pre_ids, use_cache=True).past_key_values

    def score_chunk(chunk, cache, L):
        enc = tok([suf_t.format(claim=p["text"]) for p in chunk], add_special_tokens=False, padding=True,
                  padding_side="right", return_tensors="pt").to(model.device)
        n, T = enc.input_ids.shape
        c = copy.deepcopy(cache)
        c.batch_repeat_interleave(n)
        attn = torch.cat([torch.ones(n, L, dtype=enc.attention_mask.dtype, device=model.device), enc.attention_mask], 1)
        pos = torch.arange(L, L + T, device=model.device).unsqueeze(0).expand(n, -1)
        with torch.no_grad():
            hid = model.model(input_ids=enc.input_ids, attention_mask=attn, position_ids=pos,
                              past_key_values=c, use_cache=True).last_hidden_state
            last = enc.attention_mask.sum(1) - 1
            logits = model.lm_head(hid[torch.arange(n, device=model.device), last]).float()  # only the answer position
        lp = F.log_softmax(logits, dim=-1)
        pr = torch.sigmoid(torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1))
        del c, hid
        return pr.cpu().tolist()

    import pickle
    ck = os.path.join(OUTD, f"_partial_qwen_{len(pairs)}.pkl")
    if os.path.exists(ck):
        scores = pickle.load(open(ck, "rb"))
        print(f"[qwen] resuming with {len(scores)} pairs done", flush=True)
    for n, (d, plist) in enumerate(tqdm(by_doc.items(), desc="qwen_cached", mininterval=30)):
        if all(p["pair_id"] in scores for p in plist):
            continue
        if n % 50 == 49:
            pickle.dump(scores, open(ck + ".tmp", "wb")); os.replace(ck + ".tmp", ck)
        pre, suf_t = qwen_split_prompt(tok, docs[d])
        pre_ids = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        cache = oom_safe(lambda b: [encode_prefix(pre_ids)], [None])[0]
        L = pre_ids.shape[1]
        b = max(1, min(bs, budget // L))
        for s in range(0, len(plist), b):
            chunk = plist[s:s + b]
            for p, v in zip(chunk, oom_safe(lambda ch: score_chunk(ch, cache, L), chunk)):
                scores[p["pair_id"]] = float(v)
        del cache
        torch.cuda.empty_cache()
    if os.path.exists(ck):
        os.remove(ck)
    return scores


def qwen_judge_seq(docs, pairs, bs=1):
    """Same prompt and score as qwen_judge_cached, without copying the cache: each claim is scored on top of the
    document's key-value cache, which is then cropped back to the prefix (low memory on a shared GPU)."""
    import pickle
    tok, model, yes, no = load_qwen()
    by_doc = {}
    for p in pairs:
        by_doc.setdefault(p["doc_id"], []).append(p)
    ck = os.path.join(OUTD, f"_partial_qwen_{len(pairs)}.pkl")
    scores = pickle.load(open(ck, "rb")) if os.path.exists(ck) else {}
    if scores:
        print(f"[qwen] resuming with {len(scores)} pairs done", flush=True)

    def encode_prefix(pre_ids):
        with torch.no_grad():
            return model.model(input_ids=pre_ids, use_cache=True).past_key_values

    for n, (d, plist) in enumerate(tqdm(by_doc.items(), desc="qwen_seq", mininterval=30)):
        if all(p["pair_id"] in scores for p in plist):
            continue
        if n % 50 == 49:
            pickle.dump(scores, open(ck + ".tmp", "wb")); os.replace(ck + ".tmp", ck)
        pre, suf_t = qwen_split_prompt(tok, docs[d])
        pre_ids = tok(pre, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        cache = oom_safe(lambda b: [encode_prefix(pre_ids)], [None])[0]
        L = pre_ids.shape[1]

        def reset():  # drop any claim tokens appended after the document prefix
            extra = cache.get_seq_length() - L
            if extra > 0:
                cache.crop(-extra)

        for p in plist:
            ids = tok(suf_t.format(claim=p["text"]), add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
            T = ids.shape[1]

            def run(_):
                reset()  # also restores the prefix if a previous attempt ran out of memory midway
                with torch.no_grad():
                    hid = model.model(input_ids=ids, past_key_values=cache, use_cache=True,
                                      position_ids=torch.arange(L, L + T, device=model.device).unsqueeze(0)).last_hidden_state
                    lg = model.lm_head(hid[:, -1]).float()
                reset()  # drop the claim tokens, keep the document prefix
                lp = F.log_softmax(lg, -1)
                return torch.sigmoid(torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1)).cpu().tolist()

            try:
                scores[p["pair_id"]] = float(oom_safe(run, [None])[0])
            except Exception:
                reset()
                raise
        del cache
    if os.path.exists(ck):
        os.remove(ck)
    return scores


def qwen_judge_full(docs, pairs, bs=4):
    """Reference implementation (full prompt per pair), used to validate the cached version."""
    tok, model, yes, no = load_qwen()
    tok.padding_side = "left"
    out = {}
    for s in range(0, len(pairs), bs):
        chunk = pairs[s:s + bs]
        prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT},
                                            {"role": "user", "content": f"Document: {docs[p['doc_id']]}\nClaim: {p['text']}"}],
                                           add_generation_prompt=True, tokenize=False) for p in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            lg = model(**enc).logits[:, -1, :].float()
        lp = F.log_softmax(lg, -1)
        pr = torch.sigmoid(torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1))
        for p, v in zip(chunk, pr.cpu().tolist()):
            out[p["pair_id"]] = float(v)
    # tokenisation check: prefix + suffix ids must equal the joint ids
    bad = 0
    for p in pairs[:50]:
        pre, suf_t = qwen_split_prompt(tok, docs[p["doc_id"]])
        a = tok(pre, add_special_tokens=False).input_ids + tok(suf_t.format(claim=p["text"]), add_special_tokens=False).input_ids
        b = tok(pre + suf_t.format(claim=p["text"]), add_special_tokens=False).input_ids
        bad += a != b
    print("tokenisation mismatches (prefix+suffix vs joint) in first 50:", bad)
    return out


DETECTORS = {
    "mc_roberta": lambda d, p: minicheck_encoder("mc_roberta", d, p, int(32 * BSM)),
    "mc_deberta": lambda d, p: minicheck_encoder("mc_deberta", d, p, int(16 * BSM)),
    "mc_ft5": lambda d, p: minicheck_ft5(d, p, int(16 * BSM)),
    "factcg": lambda d, p: factcg(d, p, int(16 * BSM)),
    "alignscore": lambda d, p: alignscore(d, p, int(32 * BSM)),
    "summac_zs": lambda d, p: summac_zs(d, p, int(128 * BSM)),
    "qwen_judge": lambda d, p: (qwen_judge_seq(d, p) if os.environ.get("QWEN_MODE", "cached") == "seq"
                                else qwen_judge_cached(d, p, int(32 * BSM))),
    "qwen_judge_full": lambda d, p: qwen_judge_full(d, p, 4),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("detectors", nargs="+")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N pairs (smoke test)")
    args = ap.parse_args()
    docs, pairs = load()
    if args.limit:
        pairs = pairs[:args.limit]
    for name in args.detectors:
        suffix0 = (f"_smoke{args.limit}" if args.limit else "") + os.environ.get("SUFFIX", "")
        if os.path.exists(os.path.join(OUTD, f"{name}{suffix0}.parquet")) and not os.environ.get("FORCE"):
            print(f"[{name}] already scored; skipping", flush=True)
            continue
        t0 = time.time()
        sc = DETECTORS[name](docs, pairs)
        df = pd.DataFrame({"pair_id": list(sc.keys()), "score": list(sc.values())})
        suffix = (f"_smoke{args.limit}" if args.limit else "") + os.environ.get("SUFFIX", "")
        df.to_parquet(os.path.join(OUTD, f"{name}{suffix}.parquet"), index=False)
        print(f"[{name}] {len(df)} pairs in {time.time() - t0:.0f}s; mean score {df.score.mean():.3f}", flush=True)
        del sc
        torch.cuda.empty_cache()
