# Research Paper Abstract

**Title (locked — must match everywhere):** *Evaluating Retrieval-Augmented Generation and Model-Based Memory Reliability Under Evidence Uncertainty: A Controlled Comparative Study*

**Word count: 239** · **No first-person plural — solo author**

---

## Abstract

Retrieval-augmented generation (RAG) grounds language model outputs in externally retrieved evidence, whereas memory-as-a-model architectures internalise a corpus into a dedicated memory model queried at inference time without a retrieval index. Both are reported to improve factual reliability, but they fail differently: retrieval exposes missing or conflicting evidence at inference time, while a memory model compresses evidence into parameters, discarding source and provenance. Which paradigm is more reliable under evidence uncertainty therefore remains unclear. This study presents a calibration-focused evaluation not reported in the original memory-as-a-model formulation, using a controlled comparison in which the executive reasoning model, final synthesis prompt, and decoding parameters are held fixed so that the memory paradigm is the sole independent variable. Using NarrativeQA with a released memory-model checkpoint and a BM25 retrieval baseline, the design manipulates evidence availability across supported and retrieval-verified absent conditions. Reliability is assessed through exact match and token F1 alongside expected calibration error, Brier score, and abstention accuracy, with confidence estimated both from token log-probabilities and from elicited self-report. Experiments use small models and a simplified single-turn protocol; findings should be read as evidence about this setup, not memory models in general. When evidence was absent, the memory arm answered 54.8% of questions anyway versus 9.7% for the retrieval arm, and expected calibration error was 0.512 versus 0.059, supporting the hypothesis that retrieval-based memory permits better-calibrated abstention. The findings yield preliminary design implications for systems where source reliability cannot be guaranteed.

---

## Key references

- Quek et al. (2026). *MeMo: Memory as a Model.* arXiv:2605.15156 · [code](https://github.com/arunv3rma/MeMo)
- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS
- Ofori-Tafoya, D. et al. (2024). *When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories.* ACL

---

## Experiment scope (locked — do not expand)

**Dataset:** NarrativeQA (NQA10) — 293 questions, 10 documents (75 chunks)
**Arms (3):** BM25-RAG · MeMo (`QWEN2.5-1.5b_instruct-NQA10`) · closed-book control
**Conditions (2):** evidence-supported · retrieval-verified-absent
**Metrics:** exact match · token F1 · ECE · Brier · abstention accuracy · hallucination rate · AURC

**Why no second dataset:** MeMo checkpoints are trained **per corpus**. Available checkpoints cover only BrowseComp-Plus, NarrativeQA and MuSiQue. Moving to a purpose-built conflict dataset (CONFACT, HealthContradict, RAMDocs) would require training a new MEMORY model — infeasible in this timeline.

**Cut from scope:** contradiction condition, dense retriever, second MEM checkpoint, MuSiQue, BrowseComp-Plus, HippoRAG2/NV-Embed reruns.
