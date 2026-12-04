# Research Paper Abstract (v3 — revised after 2nd review, 3 Dec)

**Target:** College Conference — abstract submission due **6 Dec 2026**, full paper due **13 Dec 2026**, conference **15–16 Dec 2026**

**Title (locked — must match everywhere):** *Evaluating Retrieval-Augmented Generation and Model-Based Memory Reliability Under Evidence Uncertainty: A Controlled Comparative Study*

**Word count: 224** · **No first-person plural — solo author** · **14/14 final checks PASS**

---

## Abstract

Retrieval-augmented generation (RAG) grounds language model outputs in externally retrieved evidence, whereas memory-as-a-model architectures internalise a corpus into a dedicated memory model queried at inference time without a retrieval index. Both are reported to improve factual reliability, but they fail differently: retrieval exposes missing or conflicting evidence at inference time, while a memory model compresses evidence into parameters, discarding source and provenance. Which paradigm is more reliable under evidence uncertainty therefore remains unclear. This study presents a calibration-focused evaluation not reported in the original memory-as-a-model formulation, using a controlled comparison in which the executive reasoning model, final synthesis prompt, and decoding parameters are held fixed so that the memory paradigm is the sole independent variable. Using NarrativeQA with a released memory-model checkpoint and a BM25 retrieval baseline, the design manipulates evidence availability across supported and retrieval-verified absent conditions. Reliability is assessed through exact match and token F1 alongside expected calibration error, Brier score, and abstention accuracy, with confidence estimated both from token log-probabilities and from elicited self-report. Experiments use small models and a simplified single-turn protocol; findings should be read as evidence about this setup, not memory models in general. It is hypothesised that retrieval-based memory permits better-calibrated abstention, whereas model-based memory remains overconfident when evidence is absent. The study aims to derive preliminary design implications for systems where source reliability cannot be guaranteed.

---

## Changes made against v2 (3 Dec, second review)

| Review point | Fix applied |
|---|---|
| "verified-absent" overclaims (BM25 threshold ≠ proof) | → **"retrieval-verified absent"** |
| "design implications for systems deployed…" a stretch for 2 small models / 1 dataset | → **"preliminary design implications for systems where…"** |
| No scope statement — could be read as a claim about memory models in general | → added: **"Experiments use small models and a simplified single-turn protocol; findings should be read as evidence about this setup, not memory models in general."** |
| Novelty line should be factual, not comparative | → **"a calibration-focused evaluation not reported in the original memory-as-a-model formulation"** |
| Redundant sentence pair ("The contribution is…" + "This study aims to answer…") | → merged into one sentence |

---

## Changes made against v1

| Review point | Fix applied |
|---|---|
| "We conclude" premature | → **"The study aims to derive..."** (proposal tense) |
| "We present / We hypothesise" | → impersonal: **"the design manipulates"**, **"Reliability is assessed"**, **"It is hypothesised"** |
| Confidence must be *meaningful*, not just correctness | → now states **two** confidence sources: **token log-probabilities (objective)** + **elicited self-report (secondary)** |
| Overconfidence must be *defined* | → operationally = high reported confidence + low observed accuracy (ECE / Brier) on the `absent` condition |
| Hypothesis too confident | → retained as an explicit **hypothesis**, with the design neutral to all three possible outcomes |
| Title too long / indirect | → adopted the reviewer's shorter, conventional title, with "RAG" spelled out for cross-discipline judges |

---

## The one structural change this review forces

**Do a feasibility spike BEFORE the abstract, not after.** See `README.md` — if the checkpoint does not download or the questions file cannot be located, the abstract must be rewritten before it is submitted.

---

## Key references

- Quek, R.W.H. et al. (2026). *MeMo: Memory as a Model.* arXiv:2605.15156. [code](https://github.com/arunv3rma/MeMo) — currently a CATS@ICML26 workshop poster.
- Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS.
- Ofori-Tafoya, D. et al. (2024). *When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories.* ACL.

---

## Experiment scope (locked — do not expand)

**Dataset:** NarrativeQA (NQA10) — 293 questions, 10 documents (75 chunks)
**Arms (3):** BM25-RAG · MeMo (`QWEN2.5-1.5b_instruct-NQA10`) · closed-book control
**Conditions (2):** evidence-supported · retrieval-verified-absent
**Metrics:** exact match · token F1 · ECE · Brier · abstention accuracy · hallucination rate · AURC

**Why no second dataset:** MeMo checkpoints are trained **per corpus**. Available checkpoints cover only BrowseComp-Plus, NarrativeQA and MuSiQue. Moving to a purpose-built conflict dataset (CONFACT, HealthContradict, RAMDocs) would require training a new MEMORY model — infeasible in this timeline.

**Cut from scope:** contradiction condition, dense retriever, second MEM checkpoint, MuSiQue, BrowseComp-Plus, HippoRAG2/NV-Embed reruns.
