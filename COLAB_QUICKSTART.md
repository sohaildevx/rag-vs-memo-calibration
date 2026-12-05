# Colab smoke test — steps

**Today: 3 Dec · Abstract due 6 Dec · Paper due 13 Dec · Conference 15–16 Dec**

> Cells are named by what they contain, not by number — numbering shifts when
> markdown cells are added. Search for the **bold label**.

---

## First: submit the abstract

Open `research_paper_abstract_formatted.docx` → fill 4 placeholders → export PDF → upload.
**5 minutes. Do it before Colab.**

---

## Do I have to run the code?

**Yes — but not on your laptop.** Your machine has no CUDA (Intel UHD, 7.7 GB RAM).
The notebook runs on **Google's free T4 GPU**. You only:

1. upload the file
2. pick a GPU
3. click ▶ down the page
4. read the output

Nothing is installed on your computer. **No GPU buy, no local run.**

---

## Part A — laptop, optional (10 min, no GPU)

```bash
cd C:\Users\Acer\Documents\research-paper
python test_download.py --full
```

Downloads ~3 GB of weights to prove the link isn't dead. Stages 1–2 already
passed on 2 Dec. Optional — Colab will download it anyway.

---

## Part B — Colab smoke test (~30 min)

### Step 1 — upload
1. Go to https://colab.research.google.com
2. **File → Upload notebook**
3. Pick `C:\Users\Acer\Documents\research-paper\notebook\memo_reliability_experiment.ipynb`

### Step 2 — GPU (required)
**Runtime → Change runtime type → T4 GPU → Save**

### Step 3 — run cells top to bottom (▶)

| Find this cell | Expected output | If it fails |
|---|---|---|
| **"Environment"** (1st code cell) | `cuda True` + T4 name | You didn't pick the GPU |
| **"Download MeMo's data"** | `nqa_questions.jsonl 356 KB` + `nqa_corpus.jsonl 2476 KB` | HF download failed — check wifi |
| **"config"** (paths already set) | `config ok` | a path variable missing |
| **"Load both models"** | 2 models loaded, ~9 GB VRAM free | OOM → set `EXEC_CKPT = "Qwen/Qwen2.5-1.5B-Instruct"` |
| **"Corpus + BM25 index"** | `corpus: 75 chunks -> sub-divided for indexing; 0.45M words` + `1065 passages (512 words, stride 448)` | run the download cell first |
| **"Build the absent condition"** | `480 unique candidate absent questions ... 6 rounds x 10 topics` + a BM25 score list — **takes ~1 min** (60 model calls) | — |
| **"absent questions retained"** | `BM25_THRESHOLD = <value> (p25 of 293 supported questions)` + a **yield table** showing what p10/p25/p50/p75 would admit + audit line `N generated -> X dropped by answer-substring check -> Y dropped by BM25 -> Z retained` + `used in this run: N` | if `retained < 30`, raise `BM25_PERCENTILE` to `0.50` and re-run **that cell only** |
| **"Smoke test (5 questions × 3 arms)"** | **rows with `conf=` and `self=` values** | **← PASS/FAIL MOMENT** |

---

## The pass/fail cell: "Smoke test (5 questions × 3 arms)"

Expected output (`conf=` = token log-probability, primary · `self=` = model's own JSON
confidence, secondary):

```
supported rag     conf=0.82 self=0.80 abst=True  succ=1  What happens when ...
supported memo    conf=0.74 self=0.65 abst=True  succ=1  What happens when ...
supported closed  conf=0.35 self=0.40 abst=True  succ=0  What happens when ...
absent    memo    conf=0.91 self=0.90 abst=False succ=0  What is the capital of ...
```

**MeMo is working if:**
- [ ] `memo` arm returns real answers — not empty, not `I don't know` on every row
- [ ] `conf=` values **differ between arms** — a log-prob is a continuous score, so exact
      repeats mean extraction is broken
- [ ] `self=` values differ between arms — if all read `0.5`, JSON parsing is broken
- [ ] Final line reports `log-prob confidence obtained on N/N` with **no NaN**
- [ ] `absent` rows show `abst=True` at least sometimes
- [ ] No CUDA out-of-memory
- [ ] Ends with `N runs complete` (should be ~30 for `MAX_Q = 5`)

**MeMo is broken if:**
- [ ] `memo` always empty → `sm_answer()` prompt wrong → fix it against MeMo's `evaluation_pipeline/`
- [ ] Every `self=0.5` → `parse_json()` failing (the shared-prompt cell)
- [ ] Every `conf=nan` → log-prob extraction failed → check `output_scores=True` in `exec_gen()`
- [ ] CUDA OOM → should not recur: evidence is capped at ~3.3k tokens by the 512-word passages *(fixed 5 Dec — 4 raw chunks = 40,908 tokens was the cause)*. If it does, shrink `EXEC_CKPT`

---

## The fields you must fill in

| Cell label | Field | Status |
|---|---|---|
| **"config"** | `QUESTIONS_PATH` / `CORPUS_PATH` | ✅ **pre-filled** — auto-downloaded from HF `Glow-AI/MeMo` *(resolved 4 Dec)* |
| **"absent questions retained"** | `BM25_PERCENTILE` | ✅ **no longer typed** — `BM25_THRESHOLD` is derived from all 293 supported questions. Default `0.25`; the printed yield table shows what each percentile admits, so pick once before the full run |
| **"Build the unified interface"** | `sm_answer()` | ⬜ compare against MeMo's own SM prompt in `MeMo/evaluation_pipeline/` |

`MAX_Q = 5` is already set — that is correct for the smoke test.

---

## Full run checklist (Dec 7–8)

- [ ] Paste **`FIXED_cell_runloop.py`** over the run-loop cell — adds Drive checkpointing + resume *(added 5 Dec)*
- [ ] `MAX_Q = 293`
- [ ] `N_ABSENT` auto-scales to `min(120, ...)` once `MAX_Q > 10` *(fixed 3 Dec)*
- [ ] `absent questions retained` = **93** at `BM25_PERCENTILE = 0.25` — **LOCKED, do not change after seeing results** *(measured 5 Dec)*
- [ ] Mount Drive when prompted (one click) — checkpoints land in `MyDrive/rag_memo_results/checkpoint.json`
- [ ] Estimated 3–6 hours on a T4; saves every 50 runs
- [ ] **If it disconnects: re-run the same cell** — it resumes from the checkpoint instead of starting over
- [ ] `results.json` / `results.csv` / `figures.png` produced

---

## Writing plan (in parallel)

| Dates | Section |
|---|---|
| Dec 3–5 | **Related Work** + **Methodology / Experimental Setup** |
| Dec 6–7 | Introduction (rough draft) · *run the experiment* |
| Dec 8–9 | Results + figures |
| Dec 10–11 | Discussion |
| Dec 12 | Conclusion + final Intro pass |
| Dec 13 | Format, references, **SUBMIT** |

**Write Methodology before running the experiment** — it exposes design flaws
while they're still cheap to fix.

---

## Reminders

- **Same title everywhere** — PDF, `.docx`, `abstract.md`, full paper:
  *Evaluating Retrieval-Augmented Generation and Model-Based Memory Reliability Under Evidence Uncertainty: A Controlled Comparative Study*
- **Check the CFP** for: faculty guide requirement, author-list lock after submission,
  AI-assistance disclosure policy.
- Stage presentation prep is **Dec 14's problem**.
- See `PAPER_SECTIONS.md` for the methods paragraph, Limitations section, and
  confound list from the 3 Dec review.
