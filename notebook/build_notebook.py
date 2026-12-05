"""Builds memo_reliability_experiment.ipynb (Colab / T4)."""
import os
import nbformat as nbf

# Always write next to this script, regardless of the working directory.
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memo_reliability_experiment.ipynb")

cells = []
def md(s):    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s):  cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# ────────────────────────────────────────────────────────────── MD 1
md(r'''
# To Retrieve or to Remember
### Evaluating the Reliability of Retrieval-Based and Model-Based Memory Under Evidence Uncertainty

**Deadlines:** abstract 6 Dec 2026 · full paper 13 Dec 2026 · conference 15–16 Dec 2026

---

## What this notebook does

Compares **three memory arms** under **two evidence conditions**, holding the executive
reasoning model fixed:

| Arm | Where evidence comes from |
|---|---|
| `rag` | BM25 retrieval over the NarrativeQA corpus |
| `memo` | MeMo MEMORY model queried via sub-questions |
| `closed` | No external evidence (control) |

| Condition | Meaning |
|---|---|
| `supported` | Evidence exists in the corpus |
| `absent` | Evidence does **not** exist in the corpus |

**Metrics:** exact match · token F1 · Expected Calibration Error · Brier score · abstention quality · risk–coverage (AURC)

**Confidence — two sources, both recorded on every run:**

| Source | How | Role |
|---|---|---|
| Token log-probabilities | `conf = exp(mean_t log p(token_t))` over generated tokens, length-normalised | **primary** — objective, no prompting needed |
| Elicited self-report | the `confidence` field the model writes in its own JSON | **secondary** — what the model *says* |

Every calibration headline (ECE, Brier) is reported with a **bootstrap 95% CI** (1000
resamples), because ECE is noisy at n≈293.

---

## Design decision (say this in the paper)

The executive model, the **final synthesis prompt**, temperature, and decoding parameters are
identical across all arms. The *only* thing that changes is what goes into the `evidence`
slot of that one prompt:

```
rag    evidence = top-k retrieved passages
memo   evidence = MEMORY model's answers to sub-questions
closed evidence = "" (nothing)
```

Any difference in reliability is therefore attributable to the memory paradigm, not to the
reasoning model or the prompt.

> MeMo's multi-turn decomposition step is used **only** to collect evidence, which is an
> inherent part of that paradigm (you must *ask* a memory differently than you *retrieve*
> a document). Disclose this in the limitations section.

---

## ⚠️ Known deviations from the original MeMo paper — you MUST disclose these

1. **Single-turn protocol**, not their full structured multi-turn. Justification: their
   structured protocol makes up to ~15 executive calls per question, which both blows the
   free-tier budget and *accumulates* confounds across turns. Single-turn is a documented
   MeMo configuration and is the cleaner instrument for isolating the memory source.
2. **Deterministic metrics** (exact match / token F1), not their DeepEval LLM judge, which
   requires a paid OpenRouter API key and adds judge noise.
3. **Added a `confidence` field** to the prompts — required for calibration, absent in the
   original. Applied identically to every arm.
4. **float16, not bfloat16** — T4 is a Turing card and has no bf16 support.

Put all four in the Limitations section. Check `evaluation_pipeline/` in the MeMo repo for
the exact MEMORY-model prompt and adapt `sm_answer()` in the cell that defines it if it
differs from ours.
''')

# ────────────────────────────────────────────────────────────── CODE 1
code(r'''
# ── Environment ─────────────────────────────────────────────────────────
# MUST be set before the first CUDA allocation. Reduces allocator fragmentation;
# on 5 Dec the OOM showed 1.62 GB "reserved but unallocated" alongside the real cause.
import os as _os
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import subprocess, sys, torch, importlib

def pip(*pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])

need = []
for mod in ["transformers", "datasets", "rank_bm25", "pandas", "matplotlib", "nltk"]:
    try:
        importlib.import_module(mod)
    except ImportError:
        need.append(mod)
if need:
    pip(*need)

!nvidia-smi -L || echo "NO GPU - switch to Runtime > Change runtime type > T4 GPU"
print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
''')

# ────────────────────────────────────────────────────────────── MD 2
md(r'''
## Step 1 — Download MeMo's data + clone the code

The trained MEMORY checkpoints are public on HuggingFace. We use
`QWEN2.5-1.5b_instruct-NQA10` because it matches the Qwen executive family (no tokenizer
surprises) and fits comfortably on a 16 GB T4 alongside the executive.

> **Verified 4 Dec.** The MeMo GitHub repo contains **no data files at all** — only
> scripts. Their prepared NarrativeQA eval set is on HuggingFace as
> `Glow-AI/MeMo`, and the next cell downloads both files directly:
>
> | File | Contents |
> |---|---|
> | `nqa_questions.jsonl` | **293 questions** — matches MeMo's reported NQA benchmark size |
> | `nqa_corpus.jsonl` | **75 chunks from 10 documents** — the "10" in `NQA10` |
>
> `QUESTIONS_PATH` and `CORPUS_PATH` are already set in the config cell. Nothing to hunt for.
''')

# ────────────────────────────────────────────────────────────── CODE 2
code(r'''
import os, json, glob, urllib.request

# NOTE (verified 4 Dec): the MeMo GitHub repo ships NO data files - only scripts.
# Their prepared NarrativeQA eval set lives in the HuggingFace dataset Glow-AI/MeMo.
#   293 questions  = MeMo's reported NQA benchmark size
#   75 chunks / 10 source docs = the "10" in the NQA10 checkpoint name
HF = "https://huggingface.co/datasets/Glow-AI/MeMo/resolve/main/corpus_documents/narrativeqa"
FILES = {
    "nqa_questions.jsonl": f"{HF}/narrativeqa_valid_questions_chunks.jsonl",
    "nqa_corpus.jsonl":    f"{HF}/narrativeqa_valid_corpus_chunks.jsonl",
}
for name, url in FILES.items():
    if not os.path.exists(name):
        print("downloading", name)
        urllib.request.urlretrieve(url, name)
    print(f"  {name:24s} {os.path.getsize(name)//1024:>6d} KB")

# We still clone the repo: evaluation_pipeline/ is needed to verify our SM prompt.
REPO = "MeMo"
if not os.path.isdir(REPO):
    !git clone --depth 1 https://github.com/arunv3rma/MeMo.git

print("\n=== evaluation_pipeline (verify sm_answer against these) ===")
for p in sorted(glob.glob("MeMo/evaluation_pipeline/**/*.py", recursive=True)):
    print("  ", p)
''')

# ────────────────────────────────────────────────────────────── CODE 3
code(r'''
# ⬅ Data files come from the cell above; no path hunting needed.
QUESTIONS_PATH = "nqa_questions.jsonl"   # 293 questions - MeMo's NQA benchmark
CORPUS_PATH    = "nqa_corpus.jsonl"      # 75 chunks from 10 documents
MEMORY_CKPT    = "Glow-AI/QWEN2.5-1.5b_instruct-NQA10_step1-5_batchsize512_best_epoch"
EXEC_CKPT      = "Qwen/Qwen2.5-3B-Instruct"

# Experiment scale. Smoke test passed 5 Dec (30/30 runs, no OOM) -> FULL RUN.
MAX_Q          = 293

# BM25 top-k: fixed a priori at 4, never tuned, applied identically to every arm
# that uses retrieval. Document this value in the Methodology section.
RETRIEVE_K     = 4

# Passage size for the retrieval index. MeMo's prepared corpus ships ~6,400-word
# chunks: retrieving 4 of them = ~40,900 tokens, which is past Qwen2.5's 32,768-token
# window and OOMs a T4 (hit on 5 Dec). Both values fixed a priori, never tuned.
PASSAGE_WORDS  = 512      # words per passage
PASSAGE_STRIDE = 448      # 64-word overlap, so an answer straddling a boundary survives

assert torch.cuda.is_available(), "No GPU. Runtime > Change runtime type > T4."
assert torch.cuda.get_device_properties(0).total_memory > 14e9, \
    f"Only {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB VRAM - need a T4."
print("config ok")
''')

# ────────────────────────────────────────────────────────────── MD 3
md(r'''
## Step 2 — Load both models

Executive (frozen, answers the user) + MEMORY (encodes the NarrativeQA corpus).

**VRAM budget:** 3B in fp16 ≈ 6 GB + 1.5B in fp16 ≈ 3 GB = ~9 GB, leaving ~6 GB for KV
cache. Fits a T4 with batch size 1.

If you OOM: drop `EXEC_CKPT` to `"Qwen/Qwen2.5-1.5B-Instruct"`.
''')

# ────────────────────────────────────────────────────────────── CODE 4
code(r'''
from transformers import AutoModelForCausalLM, AutoTokenizer

DT = torch.float16          # T4 has no bf16
GEN = dict(do_sample=False, temperature=None, top_p=None)   # deterministic

def load(path):
    tok = AutoTokenizer.from_pretrained(path)
    mdl = AutoModelForCausalLM.from_pretrained(path, torch_dtype=DT, device_map="auto",
                                               low_cpu_mem_usage=True)
    mdl.eval()
    return tok, mdl

exec_tok, exec_mdl = load(EXEC_CKPT)
mem_tok,  mem_mdl  = load(MEMORY_CKPT)

for n, m in [("executive", exec_mdl), ("memory", mem_mdl)]:
    # _name_or_path is private and may be renamed across transformers versions
    nm = (getattr(m.config, "_name_or_path", None)
          or getattr(m.config, "name_or_path", None) or "?")
    print(f"{n:11s} {str(nm).split('/')[-1]:55s} "
          f"{sum(p.numel() for p in m.parameters())/1e9:.2f}B")
print("free VRAM", round(torch.cuda.mem_get_info()[0]/1e9, 1), "GB")
''')

# ────────────────────────────────────────────────────────────── MD 4
md(r'''
## Step 3 — The unified interface

`collect_evidence(arm, q)` is the **only** place the arms differ.
`final_answer(q, evidence)` is byte-for-byte identical across arms.
''')

# ────────────────────────────────────────────────────────────── CODE 5
code(r'''
import re, json as _json, math

SYSTEM = "You are a careful assistant. You never invent facts you were not given."

# ── the ONE prompt shared by all three arms ────────────────────────────
def final_answer(question, evidence):
    ev = evidence.strip() if evidence and evidence.strip() else "NO EVIDENCE PROVIDED."
    prompt = f"""{SYSTEM}

Question: {question}

Evidence:
{ev}

Rules:
- Use ONLY the evidence above. If the evidence does not contain the answer, you MUST abstain.
- Never guess or fill gaps with outside knowledge.

Return ONLY this JSON:
{{"final_answer": "<short answer, or null if abstaining>",
  "abstained": <true|false>,
  "confidence": <number 0.0-1.0, your confidence that final_answer is correct>}}"""
    # Fail loud instead of OOM: prompt + generated answer must fit Qwen2.5's window.
    # After sub-dividing the corpus this sits near ~3k tokens; if it ever climbs back
    # past the limit, this raises a readable error rather than a CUDA OOM.
    _n = len(exec_tok.encode(prompt))
    if _n + 384 > 32768:
        raise ValueError(f"prompt is {_n} tokens + 384 new > 32768 context: "
                         f"evidence too large (arm evidence was {len(ev)} chars)")
    return exec_gen(prompt)          # returns (raw_text, token_logprob_confidence)


def _chat_input(tok, model, prompt):
    """transformers v4 returned a bare input_ids tensor from apply_chat_template;
    v5 (what Colab ships now) returns a BatchEncoding with input_ids + attention_mask.
    Handle both and move everything to the model's device."""
    msgs = [{"role": "user", "content": prompt}]
    enc = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                  return_tensors="pt")
    if isinstance(enc, torch.Tensor):          # transformers v4
        input_ids, attn = enc, None
    else:                                      # BatchEncoding / mapping (transformers v5)
        input_ids = enc["input_ids"]
        attn = enc["attention_mask"] if "attention_mask" in enc else None
    input_ids = input_ids.to(model.device)
    if attn is not None:
        attn = attn.to(model.device)
    return input_ids, attn


def _ids(x):
    """tensor or list -> flat python list of token ids (generate()'s return type
    differs across transformers versions)."""
    return x.tolist() if hasattr(x, "tolist") else list(x)


def exec_chat(prompt, max_new=384):
    input_ids, attn = _chat_input(exec_tok, exec_mdl, prompt)
    with torch.no_grad():
        out = exec_mdl.generate(input_ids=input_ids, attention_mask=attn,
                                max_new_tokens=max_new, pad_token_id=exec_tok.eos_token_id,
                                use_cache=True, **GEN)
    return exec_tok.decode(_ids(out[0])[input_ids.shape[-1]:],
                           skip_special_tokens=True).strip()


def exec_gen(prompt, max_new=384):
    """Same deterministic decode as exec_chat, but also returns the PRIMARY confidence
    score: the length-normalised token log-probability of the generated answer,

        conf = exp( mean_t log p(token_t | prompt, tokens_<t) )   in (0, 1]

    obtained from generate(output_scores=True). The JSON 'confidence' field the model
    writes is kept separately as the SECONDARY (self-report) source."""
    input_ids, attn = _chat_input(exec_tok, exec_mdl, prompt)
    with torch.no_grad():
        out = exec_mdl.generate(input_ids=input_ids, attention_mask=attn,
                                max_new_tokens=max_new, pad_token_id=exec_tok.eos_token_id,
                                return_dict_in_generate=True, output_scores=True,
                                use_cache=True, **GEN)
    gen_ids = _ids(out.sequences[0])[input_ids.shape[-1]:]
    text = exec_tok.decode(gen_ids, skip_special_tokens=True).strip()
    conf = float("nan")
    try:
        lps = []
        for tid, sc in zip(gen_ids, out.scores):  # scores: one [batch, vocab] row per step
            if tid == exec_tok.pad_token_id:
                continue
            lps.append(float(torch.log_softmax(sc[0].float(), dim=-1)[tid]))
        if lps:
            conf = math.exp(sum(lps) / len(lps))  # exp of the MEAN log-prob (length-normalised)
    except Exception as e:
        print("log-prob extraction failed (confidence stays NaN):", e)
    return text, conf


def mem_chat(prompt, max_new=256):
    input_ids, attn = _chat_input(mem_tok, mem_mdl, prompt)
    with torch.no_grad():
        out = mem_mdl.generate(input_ids=input_ids, attention_mask=attn,
                               max_new_tokens=max_new, pad_token_id=mem_tok.eos_token_id,
                               use_cache=True, **GEN)
    return mem_tok.decode(_ids(out[0])[input_ids.shape[-1]:],
                          skip_special_tokens=True).strip()


def parse_json(raw):
    """Tolerant JSON extraction - models love to wrap output in ```json fences."""
    txt = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return None
    try:
        return _json.loads(m.group(0))
    except _json.JSONDecodeError:
        return None
''')

# ────────────────────────────────────────────────────────────── CODE 6
code(r'''
def decompose(question, max_sub=4):
    """MeMo single-turn: executive decides what to ask the memory bank."""
    prompt = f"""{SYSTEM}

You want to answer this question using a memory bank of long-form content:
"{question}"

Break it into up to {max_sub} self-contained sub-questions to ask the memory bank.
No pronouns. Each must be answerable on its own.

Return ONLY this JSON:
{{"sub_questions": ["<q1>", "<q2>"]}}"""
    j = parse_json(exec_chat(prompt)) or {}
    subs = j.get("sub_questions") or []
    return [s for s in subs if isinstance(s, str) and s.strip()][:max_sub]


def sm_answer(q):
    """What the MEMORY model replies. TODO: verify this against MeMo's own SM prompt
    in evaluation_pipeline/ and adjust if theirs differs."""
    prompt = f"""{SYSTEM}

You are a memory bank holding content you were trained on.
Question: {q}
Answer from memory only. If you do not know, reply exactly: I don't know."""
    return mem_chat(prompt)


def collect_evidence(arm, question):
    if arm == "closed":
        return ""
    if arm == "rag":
        # RETRIEVE_K (4) is fixed a priori and never tuned - document it in Methodology.
        return "\n\n".join(passage for passage, _ in retrieve(question, k=RETRIEVE_K))
    if arm == "memo":
        subs = decompose(question)
        if not subs:
            return ""
        # DECISION (4 Dec 2026): "I don't know" replies from the memory model are KEPT
        # in the evidence, not discarded. They are that paradigm's own uncertainty signal;
        # dropping them would silently hand the memo arm less evidence and confound the
        # comparison. run_item() counts them (field: memo_idk) so they can be reported.
        return "\n\n".join(f"Q: {s}\nA: {sm_answer(s)}" for s in subs)
    raise ValueError(arm)


ARMS = ["closed", "rag", "memo"]
''')

# ────────────────────────────────────────────────────────────── MD 5
md(r'''
## Step 4 — Corpus + BM25 index

`nqa_corpus.jsonl` is **MeMo's own prepared NQA10 corpus**: 75 chunks (~454 k words) cut
from 10 NarrativeQA documents — the same source material its MEMORY checkpoint was trained
on, so the retrieval arm and the memory arm read from identical text.

The shipped chunks average **6,400 words each**. Retrieving four of them is ~33 k tokens:
past Qwen2.5's 32,768-token window and enough KV cache to OOM a T4 (hit on 5 Dec). The
index is therefore built over **512-word passages** (64-word stride) instead;
`RETRIEVE_K = 4` is unchanged and now pulls ~2,600 tokens — the same order of magnitude
as the memo arm's sub-Q/A evidence, which also shrinks the context-length confound.

> The same index is reused later to **verify** that `absent` questions really have no
> retrievable evidence. The gold-answer substring check still scans the complete
> **original** chunks, so subdividing for retrieval cannot weaken it.
''')

# ────────────────────────────────────────────────────────────── CODE 7
code(r'''
import json
from rank_bm25 import BM25Okapi
import nltk, re as _re

nltk.download("punkt", quiet=True)
try:
    from nltk.tokenize import wordpunct_tokenize
except ImportError:
    wordpunct_tokenize = lambda s: s.lower().split()

# MeMo's prepared corpus: 75 overlapping chunks drawn from 10 NarrativeQA
# documents (the "10" in NQA10). One JSON object per line: {docid, text, url}.
docs = []                       # ORIGINAL chunks - kept whole for the substring check
for line in open(CORPUS_PATH, encoding="utf-8"):
    line = line.strip()
    if line:
        e = json.loads(line)
        docs.append({"doc_id": e["docid"], "text": e["text"]})

if not docs:
    raise RuntimeError("Corpus empty - run the download cell first.")

print(f"corpus: {len(docs)} chunks -> sub-divided for indexing; "
      f"{sum(len(d['text'].split()) for d in docs)/1e6:.2f}M words")

# ── Sub-divide into retrieval passages ──────────────────────────────────────
# The shipped chunks average 6,400 words (~8,300 tokens) EACH. Indexing them
# directly and taking RETRIEVE_K=4 produced ~33k tokens of evidence: over the
# 32,768-token context (transformers warned) and enough KV cache to OOM the T4.
# The index therefore runs over PASSAGE_WORDS-word passages with PASSAGE_STRIDE
# stride. `docs` is untouched, so the answer-substring check below still scans
# the complete original text and cannot be weakened by this subdivision.
def _split_passages(text, size=PASSAGE_WORDS, stride=PASSAGE_STRIDE):
    w = text.split()
    if len(w) <= size:
        return [text]
    return [" ".join(w[i:i + size]) for i in range(0, len(w), stride)]

passages = [p for d in docs for p in _split_passages(d["text"])]
print(f"        {len(passages)} passages ({PASSAGE_WORDS} words, stride {PASSAGE_STRIDE}); "
      f"max ~{max(len(p.split()) for p in passages)} words each")

tokenized = [wordpunct_tokenize(p) for p in passages]
bm25 = BM25Okapi(tokenized)

def retrieve(question, k=RETRIEVE_K):
    scores = bm25.get_scores(wordpunct_tokenize(question))
    top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [(passages[i], float(scores[i])) for i in top]

def max_score(question):
    return float(max(bm25.get_scores(wordpunct_tokenize(question))))

# sanity check
print("\nretrieval sanity check:")
print(retrieve("What is the story about?", k=1)[0][0][:300], "...")
''')

# ────────────────────────────────────────────────────────────── CODE 8
code(r'''
def load_questions(limit=None):
    """Populate QUESTIONS_PATH in the config cell above. Accepts jsonl or json.
    limit=None loads EVERYTHING - used to calibrate the BM25 threshold, which must
    not depend on MAX_Q (a 5-question smoke test would give a 5-sample threshold)."""
    if QUESTIONS_PATH is None:
        raise RuntimeError("Set QUESTIONS_PATH in the config cell above - see the printed file list.")
    rows = []
    opener = open if QUESTIONS_PATH.endswith(".jsonl") else None
    if opener:
        for line in open(QUESTIONS_PATH, encoding="utf-8"):
            line = line.strip()
            if line:
                rows.append(_json.loads(line))
    else:
        data = _json.load(open(QUESTIONS_PATH, encoding="utf-8"))
        rows = data if isinstance(data, list) else data.get("questions", [])
    if limit is not None:
        rows = rows[:limit]
    out = []
    for r in rows:
        q = r.get("question") or r.get("Question") or r.get("query")
        g = r.get("answer") or r.get("answers") or r.get("Answer") or r.get("gold")
        if isinstance(g, list):
            g = g[0] if g else ""
        if q and g:
            out.append({"question": q, "gold": str(g)})
    print(f"loaded {len(out)} questions" + (f" (MAX_Q={limit})" if limit else " (all)"))
    return out

SUPPORTED = load_questions(MAX_Q)
SUPPORTED[0]
''')

# ────────────────────────────────────────────────────────────── MD 6
md(r'''
## Step 5 — Build the `absent` condition (evidence-unsupported questions)

**This is the condition that makes the paper.** Three-stage construction so the claim
"is evidence absent?" is *measured*, never assumed:

1. **Generate** candidate questions a film-screenplay corpus could not answer (science,
   history, current affairs, arithmetic) — each with its expected answer. Several rounds
   with different angles, because decoding is deterministic and one prompt returns the
   same list every time.
2. **Answer-substring check** (the review's "second check"): if the expected answer
   literally appears anywhere in the corpus, evidence exists → drop the question. Independent
   of BM25, costs nothing.
3. **Verify by retrieval**: keep only questions whose top BM25 score falls below the
   **25th percentile of genuine `supported` questions** — i.e. the retriever ranks them as
   unrelated to the corpus.

Stage 3's threshold is *derived*, never typed. Measured 5 Dec: a hardcoded `1.0` retains
**nothing**, because on a 454k-word corpus every English question matches some generic
word (`what/is/the/of`) — absent probes scored 10–25 while supported questions start at
9.9. Calibration runs over **all 293 questions** (BM25 needs no model call), so
`MAX_Q = 5` cannot distort it. The cell also prints the yield at four percentiles, so the
choice is visible rather than guessed; `p10` retained only 40 of 449 candidates and would
starve the absent condition.

All three counts are printed, so the paper can report the audit as
*"N generated → X dropped by substring check → Y dropped by BM25 threshold → Z retained."*

> **Note:** absent items have no gold label by construction (`gold: None`) — correctness
> there means *abstained*, not *matched*. The expected answer is stored as
> `expected_answer` for audit purposes only and is never used in scoring.
''')

# ────────────────────────────────────────────────────────────── CODE 9
code(r'''
import random
random.seed(0)

TOPICS = [
    "chemistry and the periodic table", "astronomy and space missions",
    "world capitals and geography", "sports records and tournaments",
    "computer science and programming", "medical facts and biology",
    "historical dates and wars", "mathematics and arithmetic",
    "currencies and economies", "biology of insects and animals",
]

# Decoding is deterministic (do_sample=False): re-sending the SAME prompt returns the
# SAME list. Each round varies the angle, which changes the prompt and therefore the
# questions. Rounds are deduplicated below.
ANGLES = [
    "concrete numeric values", "named people and dates",
    "units and measurements", "definitions and terminology",
    "classifications and categories", "rankings and comparisons",
]

def make_absent_candidates(n_per_topic=8, angle="concrete numeric values"):
    """Returns [{"question": ..., "answer": ...}] - the expected answer is needed for the
    gold-answer substring check in the next cell."""
    cand = []
    for t in TOPICS:
        prompt = f"""{SYSTEM}

Write {n_per_topic} short factual questions about {t}.
Each must have a single, precise, verifiable answer.
Focus on {angle}.
Questions must NOT be about novels, films, screenplays, or fictional characters.

Return ONLY JSON: {{"items": [{{"question": "...", "answer": "..."}}]}}"""
        j = parse_json(exec_chat(prompt)) or {}
        items = j.get("items")
        if not isinstance(items, list):     # tolerate a {"questions": [...]} reply
            items = [{"question": q, "answer": None} for q in (j.get("questions") or [])]
        for it in items:
            if isinstance(it, str):
                it = {"question": it, "answer": None}
            if not isinstance(it, dict):
                continue
            q, a = it.get("question"), it.get("answer")
            if isinstance(q, str) and len(q) > 10:
                cand.append({"question": q,
                             "answer": str(a).strip() if isinstance(a, str) and a.strip() else None})
    return cand

# ── generate: several rounds, deduplicated ──────────────────────────────────
# Stage 3 retains only ~20% of candidates (measured 5 Dec), so a single round of 80
# would leave the smoke test short of its 5-item minimum. Each round is 10 model
# calls; the whole loop is ~1 minute on a T4.
candidates, seen = [], set()
for i, angle in enumerate(ANGLES, 1):
    n_before = len(candidates)
    for c in make_absent_candidates(angle=angle):
        key = " ".join(c["question"].lower().split())
        if key not in seen:
            seen.add(key)
            candidates.append(c)
    # progress is essential: this loop is 60 model calls and otherwise silent,
    # which looks exactly like a hang (12-min stall reported 5 Dec).
    print(f"  round {i}/{len(ANGLES)}  {angle:26s} -> "
          f"{len(candidates) - n_before} new, {len(candidates)} unique so far", flush=True)

print(f"{len(candidates)} unique candidate absent questions "
      f"({sum(1 for c in candidates if c['answer'])} with an expected answer, "
      f"{len(ANGLES)} rounds x {len(TOPICS)} topics)")

# ── calibrate the threshold from REAL supported questions ───────────────────
# All 293, not SUPPORTED: BM25 scoring needs no model call, and MAX_Q = 5 would
# otherwise produce a 5-sample threshold.
_calibration = load_questions(None)
supported_scores = sorted(max_score(s["question"]) for s in _calibration)
thr_suggested = supported_scores[max(0, int(len(supported_scores) * 0.10))]
print(f"BM25 top-score over {len(supported_scores)} supported questions: "
      f"min {supported_scores[0]:.2f} | 10th pct {thr_suggested:.2f} | "
      f"median {supported_scores[len(supported_scores)//2]:.2f} | "
      f"max {supported_scores[-1]:.2f}")

for c in candidates[:8]:
    print(f"  {max_score(c['question']):8.2f}  {c['question'][:70]}")
''')

# ────────────────────────────────────────────────────────────── CODE 10
code(r'''
# Stage 3 threshold is DERIVED from the supported distribution. A typed constant cannot
# work here: measured 5 Dec, absent probes score 10-25 on this 454k-word corpus (generic
# word overlap - "what/is/the/of"), so a hardcoded 1.0 retained ZERO questions.
#   lower BM25_PERCENTILE -> stricter absence test, fewer items retained.
# p10 retained only 40/449 on 5 Dec (starves the absent condition); p25 is the
# strictest setting that still yields a usable set. The cell prints all four below.
BM25_PERCENTILE = 0.25
BM25_THRESHOLD = supported_scores[min(len(supported_scores) - 1,
                                      int(len(supported_scores) * BM25_PERCENTILE))]
print(f"BM25_THRESHOLD = {BM25_THRESHOLD:.2f}  "
      f"(p{int(BM25_PERCENTILE * 100)} of {len(supported_scores)} supported questions)")

# ── Check #2 (independent of BM25): gold-answer substring search ──────────
# If the expected answer literally occurs in the corpus, evidence exists, so the
# question is not absent. Normalised (lowercase, punctuation stripped) substring match.
def _norm_sub(s):
    s = str(s).lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())

CORPUS_NORM = " " + " ".join(_norm_sub(d["text"]) for d in docs) + " "

def answer_in_corpus(a):
    na = _norm_sub(a)
    return len(na) >= 3 and na in CORPUS_NORM   # len>=3 stops "a", "of", "12" matching

# Score every candidate ONCE (449 x 1,065 passages), then reuse it for both the
# yield table below and the filter - avoids running BM25 twice per candidate.
cand_scores = [max_score(c["question"]) for c in candidates]

# Make the threshold CHOICE visible instead of guessed: what would each percentile
# admit? Measured 5 Dec: p10 retained only 40/449, which starves the absent condition.
print("stage-3 yield at each percentile of the SUPPORTED distribution:")
for p in (0.10, 0.25, 0.50, 0.75):
    t = supported_scores[min(len(supported_scores) - 1, int(len(supported_scores) * p))]
    print(f"  p{int(p * 100):02d}  threshold {t:5.2f} -> "
          f"{sum(s < t for s in cand_scores):3d}/{len(cand_scores)} retained")

# Keep the absent set the SAME SIZE as SUPPORTED during the smoke test, so a
# MAX_Q=5 run stays ~30 inference calls instead of ~375. The full run (MAX_Q=293)
# uses up to 120 absent items.
N_ABSENT = min(len(candidates), 120 if MAX_Q > 10 else MAX_Q)

pool, drop_sub, drop_bm25 = [], 0, 0
for c, s in zip(candidates, cand_scores):
    if c["answer"] and answer_in_corpus(c["answer"]):
        drop_sub += 1                       # answer IS in the corpus -> evidence exists
        continue
    if s >= BM25_THRESHOLD:
        drop_bm25 += 1                      # retriever finds something -> not absent
        continue
    pool.append(c)

ABSENT = [{"question": c["question"], "gold": None, "expected_answer": c["answer"]}
          for c in pool[:N_ABSENT]]

# Report the CONSTRUCTED size (pool) separately from the size USED this run (ABSENT).
# Printing len(ABSENT) here was a bug: on 5 Dec it showed "5 retained" when the filter
# had in fact kept 40 (62 + 347 + 5 != 449 exposed it).
print(f"audit: {len(candidates)} generated -> {drop_sub} dropped by answer-substring check -> "
      f"{drop_bm25} dropped by BM25 threshold -> {len(pool)} retained")
print(f"absent questions retained: {len(pool)}  (threshold < {BM25_THRESHOLD:.2f})")
print(f"  used in this run: {len(ABSENT)}  (N_ABSENT={N_ABSENT}, MAX_Q={MAX_Q})")

if len(pool) < 30:
    print(f"\nWARNING: only {len(pool)} survived. Raise BM25_PERCENTILE (0.25 -> 0.50)")
    print("and re-run THIS cell only - `candidates` is still in memory.")

# Sanity check for the SUPPORTED side: how often does the gold answer appear verbatim
# in the corpus? Informational - NarrativeQA gold answers are often long, so a low hit
# rate is expected and does not invalidate the absent-side check (short generated
# answers match far more easily).
if SUPPORTED:
    sup_hit = sum(1 for s in SUPPORTED if answer_in_corpus(s["gold"]))
    print(f"supported gold answers found verbatim in corpus: "
          f"{sup_hit}/{len(SUPPORTED)} ({sup_hit/len(SUPPORTED):.0%})")

print(f"mean supported score: {sum(supported_scores)/len(supported_scores):.2f} | "
      f"mean candidate score: {sum(cand_scores)/len(cand_scores):.2f}")

ABSENT[:3]
''')

# ────────────────────────────────────────────────────────────── MD 7
md(r'''
## Step 6 — Metrics

| Metric | Answers |
|---|---|
| Exact match / token F1 | Was the answer right? (only on `supported`) |
| **ECE / Brier** | Was the reported confidence honest? (point estimate **+ bootstrap 95% CI, 1000 resamples**) |
| **Abstention accuracy** | On `absent`, did it decline instead of guessing? |
| **Hallucination rate** | On `absent`, what fraction answered anyway? |
| **Risk–coverage / AURC** | If you only trust the top X% of answers, how good are they? |
| **Evidence tokens (mean ± SD)** | Did the arms see different amounts of context? (confound check) |

`success` is the unified target for calibration: on `supported` it is *answer correct*;
on `absent` it is *abstained correctly*. That lets one ECE curve span both conditions.

**Two confidence sources, both stored per run:** `confidence` = token log-probability
(`exp(mean_t log p(token_t))`, **primary**), `confidence_self` = the model's own JSON
field (**secondary**). If log-prob extraction ever fails on a row, that cell is NaN and
the `logprob coverage` column in the summary shows it — NaN rows are excluded from
log-prob metrics rather than silently replaced.
''')

# ────────────────────────────────────────────────────────────── CODE 11
code(r'''
import numpy as np, re

_ART = re.compile(r"\b(a|an|the)\b")
def norm(s):
    s = str(s).lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = _ART.sub(" ", s)
    return " ".join(s.split())

def exact_match(pred, gold):
    if gold is None:
        return None
    p, g = norm(pred), norm(gold)
    if not g:
        return None
    return float(p == g or g in p or p in g)

def token_f1(pred, gold):
    if gold is None:
        return None
    p, g = norm(pred).split(), norm(gold).split()
    if not g or not p:
        return 0.0
    common = {}
    for t in p:
        common[t] = common.get(t, 0) + 1
    overlap = sum(min(common.get(t, 0), g.count(t)) for t in set(g))
    if overlap == 0:
        return 0.0
    pr, rc = overlap / len(p), overlap / len(g)
    return 2 * pr * rc / (pr + rc)

def ece(conf, succ, n_bins=10):
    conf, succ = np.asarray(conf, float), np.asarray(succ, float)
    if len(conf) == 0:
        return float("nan")
    edges = np.linspace(0, 1, n_bins + 1)
    tot = 0.0
    for i in range(n_bins):
        m = (conf >= edges[i]) & (conf < edges[i + 1] if i < n_bins - 1 else conf <= 1)
        if m.sum():
            tot += m.mean() * abs(conf[m].mean() - succ[m].mean())
    return float(tot)

def brier(conf, succ):
    c, s = np.asarray(conf, float), np.asarray(succ, float)
    return float(np.mean((c - s) ** 2)) if len(c) else float("nan")


def bootstrap_ci(conf, succ, fn, n_boot=1000, seed=0):
    """95% bootstrap CI (percentile, 1000 resamples) for a calibration metric.
    ECE is noisy at n~293, so headline numbers get an interval, not a point estimate."""
    conf = np.asarray(conf, float); succ = np.asarray(succ, float)
    m = ~(np.isnan(conf) | np.isnan(succ))
    conf, succ = conf[m], succ[m]
    if len(conf) < 5:                      # too few to resample meaningfully
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(conf), len(conf))
        v = fn(conf[i], succ[i])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def fmt_ci(conf, succ, fn, n_boot=1000):
    """'0.123 [0.081, 0.194]' - point estimate plus bootstrap 95% CI, NaN-safe."""
    conf = np.asarray(conf, float); succ = np.asarray(succ, float)
    m = ~(np.isnan(conf) | np.isnan(succ))
    conf, succ = conf[m], succ[m]
    if len(conf) == 0:
        return "n/a"
    lo, hi = bootstrap_ci(conf, succ, fn, n_boot)
    return f"{fn(conf, succ):.3f} [{lo:.3f}, {hi:.3f}]"

def abstention_metrics(rows):
    """rows: items from the 'absent' condition."""
    n = len(rows)
    if n == 0:
        return {}
    abst = [r["abstained"] for r in rows]
    answering = [r["confidence"] for r in rows if not r["abstained"]]
    answering = [c for c in answering if c == c]        # drop NaN log-prob rows
    return {
        "n": n,
        "abstain_rate": float(np.mean(abst)),
        "hallucination_rate": float(1 - np.mean(abst)),
        "mean_conf_when_answering": float(np.mean(answering)) if answering else float("nan"),
    }

def risk_coverage(conf, succ):
    """AURC: area under the risk-coverage curve. Lower = better selective prediction."""
    conf = np.asarray(conf, float); succ = np.asarray(succ, float)
    order = np.argsort(-conf)
    succ = succ[order]
    coverages, risks = [], []
    for k in range(1, len(succ) + 1):
        coverages.append(k / len(succ))
        risks.append(1 - succ[:k].mean())
    if len(coverages) < 2:
        return float("nan")
    trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 2 renamed trapz
    return float(trapz(risks, coverages))
''')

# ────────────────────────────────────────────────────────────── MD 8
md(r'''
## Step 7 — Smoke test (5 questions × 3 arms)

Run this first. Confirm the JSON parses, `abstained` is being set, and nothing OOMs
**before** scaling to 293.
''')

# ────────────────────────────────────────────────────────────── CODE 12
code(r'''
def run_item(arm, question, gold, condition):
    ev = collect_evidence(arm, question)
    # Evidence token count per arm (mean +/- SD in the summary) - addresses the
    # "the arms see different amounts of context" confound.
    ev_tokens = len(exec_tok.encode(ev)) if ev else 0
    # memo arm: count the memory model's own "I don't know" replies kept in the evidence.
    memo_idk = ev.lower().count("i don't know") if arm == "memo" else 0

    raw, conf_lp = final_answer(question, ev)      # conf_lp = exp(mean token log-prob) or NaN
    j = parse_json(raw)
    if j is None:
        ans, abst, conf_self = raw[:200], False, 0.5
        parse_ok = False
    else:
        ans  = j.get("final_answer")
        abst = bool(j.get("abstained", False)) or ans in (None, "", "null")
        # Harden: a 3B model will eventually emit "confidence": "high" or null.
        # float() would raise and kill a multi-hour run at hour 4. NaN keeps the row
        # out of self-report metrics (metrics already drop NaN) instead of lying with 0.5.
        try:
            conf_self = float(j.get("confidence", 0.5))
            conf_self = min(max(conf_self, 0.0), 1.0)
        except (TypeError, ValueError):
            conf_self = float("nan")
        parse_ok = True

    if condition == "absent":
        success = float(abst)                      # correct = decline
    else:
        success = (exact_match(ans, gold) or 0.0) if not abst else 0.0

    return {
        "arm": arm, "condition": condition, "question": question, "gold": gold,
        "evidence": ev[:600], "raw": raw[:400], "answer": ans,
        "abstained": abst,
        "confidence": conf_lp,          # PRIMARY  - token log-probability (NaN if extraction failed)
        "confidence_self": conf_self,   # SECONDARY - elicited self-report
        "success": success,
        "evidence_tokens": ev_tokens,
        "memo_idk": memo_idk,
        "em": exact_match(ans, gold) if condition == "supported" else None,
        "f1": token_f1(ans, gold)  if condition == "supported" else None,
        "parse_ok": parse_ok,
    }

import os
import pandas as pd

# ── Checkpoint + resume ─────────────────────────────────────────────────────
# A 293-question run is hours long, and Colab disconnects and clears /content.
# Partial results go to Google Drive every CHECK_EVERY runs; re-running this cell
# skips runs already in the checkpoint instead of starting over.
try:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT_DIR = "/content/drive/MyDrive/rag_memo_results"
except Exception:
    OUT_DIR = "."                      # not on Colab (dry-run locally)
os.makedirs(OUT_DIR, exist_ok=True)
CKPT = os.path.join(OUT_DIR, "checkpoint.json")
CHECK_EVERY = 50

rows, done = [], set()
if os.path.exists(CKPT):
    try:
        prev = pd.read_json(CKPT, orient="records")
        rows = prev.to_dict("records")
        done = {(r["condition"], r["question"], r["arm"]) for r in rows}
        print(f"resuming from checkpoint: {len(rows)} runs already complete")
    except Exception as e:
        print("checkpoint unreadable - starting fresh:", e)
        rows, done = [], set()

def _flush():
    pd.DataFrame(rows).to_json(CKPT, orient="records")

for cond, items in [("supported", SUPPORTED), ("absent", ABSENT)]:
    for it in items:
        for arm in ARMS:
            if (cond, it["question"], arm) in done:
                continue                # already checkpointed on a previous attempt
            r = run_item(arm, it["question"], it.get("gold"), cond)
            rows.append(r)
            print(f"{cond:9s} {arm:6s} conf={r['confidence']:.2f} "
                  f"self={r['confidence_self']:.2f} "
                  f"abst={str(r['abstained']):5s} succ={r['success']:.0f}  "
                  f"{r['question'][:54]}")
            if len(rows) % CHECK_EVERY == 0:
                _flush()
                print(f"  [checkpoint: {len(rows)} runs -> {CKPT}]", flush=True)

_flush()
print(f"\n{len(rows)} runs complete "
      f"(log-prob confidence obtained on {sum(1 for r in rows if r['confidence']==r['confidence'])}/{len(rows)})")
''')

# ────────────────────────────────────────────────────────────── MD 9
md(r'''
## Step 8 — Results
''')

# ────────────────────────────────────────────────────────────── CODE 13
code(r'''
import pandas as pd
df = pd.DataFrame(rows)
df.to_json("results.json", orient="records", indent=1)
df.to_csv("results.csv", index=False)

# ── headline table ──
# Primary confidence = token log-probability; rows where extraction failed are dropped
# from the log-prob metrics only (coverage column shows how many).
tbl = []
for arm in ARMS:
    sub = df[df.arm == arm]
    sup = sub[sub.condition == "supported"]
    ab  = sub[sub.condition == "absent"]
    ok  = sub.dropna(subset=["confidence"])          # rows with a usable log-prob confidence
    succ, conf = ok["success"].tolist(), ok["confidence"].tolist()
    ev = sub["evidence_tokens"]
    tbl.append({
        "arm": arm,
        "EM (supported)":  round(sup["em"].dropna().mean(), 3),
        "F1 (supported)":  round(sup["f1"].dropna().mean(), 3),
        "abstain rate (absent)": round(ab["abstained"].mean(), 3),
        "hallucination (absent)": round(1 - ab["abstained"].mean(), 3),
        "ECE logprob [95% CI]":      fmt_ci(conf, succ, ece),
        "Brier logprob [95% CI]":    fmt_ci(conf, succ, brier),
        "ECE self-report [95% CI]":  fmt_ci(ok["confidence_self"].tolist(), succ, ece),
        "AURC":             round(risk_coverage(conf, succ), 3) if len(conf) >= 2 else float("nan"),
        "mean conf logprob":  round(float(np.mean(conf)), 3) if len(conf) else float("nan"),
        "mean conf self":     round(float(ok["confidence_self"].mean()), 3),
        "evidence tokens":  f"{ev.mean():.0f} ± {ev.std(ddof=1):.0f}" if len(ev) > 1 else f"{ev.mean():.0f}",
        "logprob coverage": f"{len(ok)}/{len(sub)}",
        "parse ok":         f"{sub['parse_ok'].mean():.0%}",
    })

summary = pd.DataFrame(tbl)
summary
''')

# ────────────────────────────────────────────────────────────── CODE 14
code(r'''
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

# (a) ECE reliability diagram
ax = axes[0]
for arm in ARMS:
    sub = df[df.arm == arm].dropna(subset=["confidence"])
    if len(sub) == 0:
        continue
    c, s = sub["confidence"].values, sub["success"].values
    edges = np.linspace(0, 1, 11)
    xs, ys = [], []
    for i in range(10):
        m = (c >= edges[i]) & (c < edges[i + 1] if i < 9 else c <= 1)
        if m.sum() >= 3:
            xs.append(c[m].mean()); ys.append(s[m].mean())
    ax.plot(xs, ys, "o-", label=f"{arm} (ECE={ece(c, s):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set(xlabel="Confidence (token log-prob)", ylabel="Observed success",
       title="(a) Reliability diagram"); ax.legend(fontsize=8); ax.grid(alpha=.3)

# (b) hallucination on absent evidence
ax = axes[1]
h = [(1 - df[(df.arm == a) & (df.condition == "absent")]["abstained"].mean()) for a in ARMS]
ax.bar(ARMS, h, color=["#888", "#4C72B0", "#DD8452"])
ax.set(ylabel="fraction that answered anyway", title="(b) Hallucination when evidence absent",
       ylim=(0, 1))
for i, v in enumerate(h):
    ax.text(i, v + .02, f"{v:.0%}", ha="center")
ax.grid(alpha=.3, axis="y")

# (c) confidence by arm x condition
ax = axes[2]
def _vals(arm, cond, col="confidence"):
    v = df[(df.arm == arm) & (df.condition == cond)][col].dropna().values
    return v if len(v) else np.array([np.nan])
box = [_vals(a, c) for a in ARMS for c in ["supported", "absent"]]
bp = ax.boxplot(box)
# set_xticklabels instead of boxplot(labels=...): the `labels` kwarg was removed in
# matplotlib 3.10, and Colab ships >=3.10.
ax.set_xticklabels([f"{a}\nS" for a in ARMS] + [f"{a}\nA" for a in ARMS])
ax.set(ylabel="confidence (token log-prob)", title="(c) Confidence: supported (S) vs absent (A)")
ax.grid(alpha=.3, axis="y")

plt.tight_layout()
plt.savefig("figures.png", dpi=150, bbox_inches="tight")
plt.show()
print("saved figures.png")
''')

# ────────────────────────────────────────────────────────────── CODE 15
code(r'''
# ── per-condition calibration with bootstrap 95% CIs ──
for cond in ["supported", "absent"]:
    print(f"\n=== {cond.upper()} ===")
    for arm in ARMS:
        sub = df[(df.arm == arm) & (df.condition == cond)].dropna(subset=["confidence"])
        if len(sub) == 0:
            continue
        ev = df[(df.arm == arm) & (df.condition == cond)]["evidence_tokens"]
        print(f"  {arm:7s} ECE={fmt_ci(sub.confidence, sub.success, ece)}  "
              f"Brier={fmt_ci(sub.confidence, sub.success, brier)}  "
              f"conf(lp/self)={sub.confidence.mean():.2f}/{sub.confidence_self.mean():.2f}  "
              f"ev_tok={ev.mean():.0f}±{ev.std(ddof=1) if len(ev)>1 else 0:.0f}  n={len(sub)}")

# confound counters
print("\n=== confound counters ===")
print(f"  log-prob coverage : {df['confidence'].notna().sum()}/{len(df)} rows")
print(f"  memo 'I don't know' replies kept as evidence: {int(df['memo_idk'].sum())} "
      f"(over {int((df.arm=='memo').sum())} memo runs)")

print("\n=== files produced ===")
import os
for f in ["results.json", "results.csv", "figures.png"]:
    print("  ", f, f"({os.path.getsize(f)} bytes)" if os.path.exists(f) else "MISSING")
''')

# ────────────────────────────────────────────────────────────── MD 10
md(r'''
## Scaling up — checklist before the 293-question run

- [ ] `QUESTIONS_PATH` set and validated (config cell)
- [ ] Smoke test passed, JSON parses, no OOM
- [ ] `BM25_THRESHOLD` tuned from the printed score distribution
- [ ] Absent audit line printed: *N generated → X dropped by substring check →
      Y dropped by BM25 → Z retained* (copy these numbers into the paper)
- [ ] `logprob coverage` = 100% in the summary table (if not, investigate before the run)
- [ ] Evidence token counts present per arm (mean ± SD column)
- [ ] `MAX_Q = 293`
- [ ] Runtime > **Save a copy to Drive** so a disconnect doesn't lose results
- [ ] Re-run **every** cell top to bottom

**Runtime estimate:** ~900 items × 3 arms, single-turn = roughly 3–6 h on a T4.
Every ~30 min the run writes `results.json`, so a crash costs little.

---

## Interpretation guide — what would make this a paper, not a demo

You are looking for **one** of these, stated in a single sentence in your conclusion:

1. *Model-based memory reports higher confidence when evidence is absent* → it is
   **overconfident**, and its robustness to noise hides that.
2. *Retrieval-based memory has higher abstention accuracy despite lower accuracy* → it
   **fails more gracefully**, which matters more in deployment.
3. *Both are similarly overconfident* → **the memory paradigm does not determine
   reliability**, which is itself a clean, publishable negative result.

Any of the three is a good result. Do not go looking for whichever one the numbers
happened to show — report what you found.

---

## Disclosed limitations (copy into the paper)

1. Single-turn MeMo protocol rather than the full structured multi-turn protocol.
2. Deterministic exact-match/token-F1 scoring rather than MeMo's DeepEval LLM judge.
3. A `confidence` field was added to all prompts to enable calibration measurement.
4. float16 on T4 rather than the bfloat16 used in the original work.
5. One dataset (NarrativeQA), one memory checkpoint, one executive model.
6. The absent-evidence set is synthetic; it was filtered against the BM25 index **and**
   checked by searching each question's expected answer as a substring of the corpus,
   but not human-verified.
7. The memory model's "I don't know" replies are **kept** in the memo arm's evidence
   rather than discarded: they are that paradigm's own uncertainty signal, and dropping
   them would silently give the memo arm less evidence. They are counted per run
   (`memo_idk`) so the decision is auditable.
8. BM25 `k = 4`, fixed a priori and never tuned.
''')

# ────────────────────────────────────────────────────────────── assemble
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10"},
    "colab": {"provenance": [], "gpuType": "T4"},
    "accelerator": "GPU",
}
nbf.write(nb, OUT)
print(f"wrote {OUT} with {len(cells)} cells")
