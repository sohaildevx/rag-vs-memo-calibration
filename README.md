# Evaluating Retrieval-Augmented Generation and Model-Based Memory Reliability Under Evidence Uncertainty: A Controlled Comparative Study

*(Working short title: "To Retrieve or to Remember" — the full locked title above must appear in every submitted file.)*

## Deadline tracker

| Date | Milestone | Status |
|---|---|---|
| **6 Dec 2026** | Abstract submission | ✅ **submitted 5 Dec** (email + PDF) |
| **7–8 Dec 2026** | Full 293-question run on Colab | ⬜ |
| **9–11 Dec 2026** | Results + figures | ⬜ |
| **13 Dec 2026** | Full paper submission | ⬜ |
| **15–16 Dec 2026** | Conference | ⬜ |

## Files

| Path | What it is |
|---|---|
| `abstract.md` | 218-word abstract, ready to paste into the submission format |
| `notebook/memo_reliability_experiment.ipynb` | The Colab experiment notebook (25 cells) |
| `notebook/build_notebook.py` | Source of truth — edit this, then re-run it to regenerate the `.ipynb` |

## Experiment (scope locked — do not expand)

- **Dataset:** NarrativeQA, 293 questions
- **Arms:** `rag` (BM25) · `memo` (MeMo `QWEN2.5-1.5b_instruct-NQA10`) · `closed` (control)
- **Conditions:** `supported` · `absent` (BM25-verified as having no retrievable evidence)
- **Metrics:** exact match · token F1 · ECE · Brier · abstention accuracy · hallucination rate · AURC
- **Control:** same executive model, same final synthesis prompt, same temperature across all arms — only the `evidence` slot changes

## Schedule (revised: feasibility spike BEFORE the abstract)

The reviewer's strongest point: **do not promise an experiment you have not confirmed you can run.** Checkpoints are per-corpus and must be proven downloadable before the abstract commits to them.

```
Nov 29–30       READ THE CFP + feasibility spike (below) — ~3 hours on Colab
Dec 1           confirm or revise the abstract; supervisor review
Dec 2–5         submit abstract
Dec 6           (buffer — catch-up day)
Dec 7           full 293-question run setup; QUESTIONS_PATH + BM25_THRESHOLD
Dec 8           full run (~3–6 h on T4) — save copy to Drive first
Dec 9           analysis + tables
Dec 10–11       figures + Results/Discussion
Dec 12–13       Intro, Related Work, Limitations; format per CFP; SUBMIT
```

**Parallelize:** draft Introduction and Related Work from Dec 7 — neither depends on results.

### Feasibility spike — run these four cells before writing a word of the abstract

1. `hf_hub_download("Glow-AI/QWEN2.5-1.5b_instruct-NQA10_step1-5_batchsize512_best_epoch", ...)` — **does the checkpoint actually download?** Gated repos and 404s exist. This is the single assumption the whole paper rests on.
2. Load it, run one forward pass, get a valid string back.
3. Load the executive, run one call, confirm the JSON parses.
4. ~~Find the 293 questions (`QUESTIONS_PATH`) and the corpus MeMo was trained on~~ — **RESOLVED 4 Dec.** The GitHub repo has no data files; both live in HF dataset `Glow-AI/MeMo`. `nqa_questions.jsonl` = **293 questions**, `nqa_corpus.jsonl` = **75 chunks from 10 documents** (the "10" in `NQA10`).

**Pass →** submit the abstract as written. **Fail →** rewrite the abstract around what *is* downloadable before Dec 6.

### Record these two numbers — the review demands them

| Measure | Why |
|---|---|
| **Evidence token count per arm** (RAG passages vs. MeMo sub-Q/A pairs) | Controls the "different context length" objection. Report mean ± SD per arm. ✅ **recorded automatically** (`evidence_tokens`, shown per arm in the summary table). |
| **Does the corpus support the `absent` condition?** | ✅ **two automatic checks**: each absent question's expected answer is searched as a substring of the corpus, and its top BM25 score must fall below `BM25_THRESHOLD` — **derived** as the 25th percentile of all 293 supported questions, with the yield at four percentiles printed so the choice is visible. Both drop counts are printed as an audit line (constructed pool *and* items used this run). Plus the supported-side sanity check (`supported gold answers found verbatim in corpus`). |

MeMo's protocol difference is **not** a confound to be eliminated — the interaction protocol *is part of* the memory paradigm. Equalising it would destroy the comparison. State this explicitly, then report the two measures above so reviewers can see the residual differences.

## Notebook status

✅ Notebook validates (`nbformat`), all 15 code cells parse, zero syntax errors.
✅ **Smoke-tested end-to-end on Colab 5 Dec — PASS.** 30/30 runs, log-prob confidence on 30/30, no OOM, parse 100%. Three bugs found and fixed same day:
   - **Evidence was 40,908 tokens** (4 raw chunks × ~8,300) against a 32,768-token window → corpus now indexed as 512-word passages, RAG evidence **3,340 tokens**.
   - **`BM25_THRESHOLD = 1.0` retained zero absent questions** (absent probes score 10–25 on this corpus) → threshold now derived from all 293 supported questions; default **p25 = 16.66 → 93 retained of 449** (locked — do not change after seeing results).
   - **Audit line printed `len(ABSENT)` instead of the constructed pool** (showed "5 retained" when the filter kept 40; `62+347+5 ≠ 449` exposed it) → now prints both pool and used-this-run.
✅ **Checkpoint + resume added 5 Dec** — partial results save to Drive every 50 runs (`MyDrive/rag_memo_results/checkpoint.json`); re-running the cell skips completed runs. Protects the 3–6 h full run against Colab disconnects.
❌ **Not executed end-to-end at full scale** — this machine has no GPU; `MAX_Q = 293` runs on Colab Dec 7–8.

Run it on Colab and expect to touch two things:

1. ~~**`QUESTIONS_PATH`**~~ — **RESOLVED 4 Dec.** Auto-set to `nqa_questions.jsonl`, downloaded from HF dataset `Glow-AI/MeMo`. No hunting required.
2. ~~**`BM25_THRESHOLD`**~~ — **RESOLVED 5 Dec.** Derived automatically as the 25th percentile of all 293 supported questions (a typed constant cannot work: on a 454k-word corpus every English question scores 10–25). The cell prints the yield at p10/p25/p50/p75 so the choice is made on data. Smoke test measured: p10 kept 48 of 449, **p25 kept 111** (audit: 449 → 62 substring → 294 BM25 → 93 retained).
3. **`sm_answer()`** (the cell defining `decompose`) — I approximated the MEMORY model's prompt. Compare against MeMo's own SM prompt under `evaluation_pipeline/` and adjust.

## Four deviations you must disclose in Limitations

1. Single-turn MeMo protocol, not their structured multi-turn.
2. Exact match / token F1, not their DeepEval LLM judge (which needs a paid API key).
3. A `confidence` field added to all prompts (required for calibration; absent in the original).
4. float16 on T4, not bfloat16 (T4 has no bf16).

Plus: one dataset, one memory checkpoint, one executive model, synthetic absent-evidence set.

## What result would count as a success

Any one of these is publishable — report whichever the numbers actually show:

1. Model-based memory reports **higher confidence when evidence is absent** → it is overconfident, and noise-robustness conceals that.
2. Retrieval-based memory has **higher abstention accuracy despite lower answer accuracy** → it fails more gracefully.
3. Both are **equally overconfident** → the memory paradigm does not determine reliability. A clean negative result.

## Key references

- Quek et al. (2026). *MeMo: Memory as a Model.* arXiv:2605.15156 · [code](https://github.com/arunv3rma/MeMo)
- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS
- Mallen et al. (2023). *When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories.* ACL, pp. 9802–9822
