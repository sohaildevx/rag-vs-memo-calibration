# Evaluating Retrieval-Augmented Generation and Model-Based Memory Reliability Under Evidence Uncertainty: A Controlled Comparative Study

Code, experiment notebook, and full paper for a controlled comparison of two ways of giving factual knowledge to a language model — **retrieval at inference time (RAG)** and **corpus-specific model-based memory (MeMo)** — evaluated on *calibration and abstention*: whether each paradigm knows when it does not have the evidence to answer.

## Abstract

Retrieval-augmented generation (RAG) grounds language model outputs in externally retrieved evidence, whereas memory-as-a-model architectures internalise a corpus into a dedicated memory model queried at inference time without a retrieval index. Both are reported to improve factual reliability, but they fail differently: retrieval exposes missing or conflicting evidence at inference time, while a memory model compresses evidence into parameters, discarding source and provenance. Which paradigm is more reliable under evidence uncertainty therefore remains unclear. This study presents a calibration-focused evaluation not reported in the original memory-as-a-model formulation, using a controlled comparison in which the executive reasoning model, final synthesis prompt, and decoding parameters are held fixed so that the memory paradigm is the sole independent variable. Using NarrativeQA with a released memory-model checkpoint and a BM25 retrieval baseline, the design manipulates evidence availability across supported and retrieval-verified absent conditions. Reliability is assessed through exact match and token F1 alongside expected calibration error, Brier score, and abstention accuracy, with confidence estimated both from token log-probabilities and from elicited self-report. Experiments use small models and a simplified single-turn protocol; findings should be read as evidence about this setup, not memory models in general. When evidence was absent, the memory arm answered 54.8% of questions anyway versus 9.7% for the retrieval arm, and expected calibration error was 0.512 versus 0.059, supporting the hypothesis that retrieval-based memory permits better-calibrated abstention. The findings yield preliminary design implications for systems where source reliability cannot be guaranteed.

## Experiment design

The scope is locked to one dataset, three arms, and two conditions:

| Component | Setting |
|---|---|
| Dataset | NarrativeQA (NQA10 subset) — 293 questions over 75 corpus chunks (~454k words) |
| Executive model | `Qwen/Qwen2.5-3B-Instruct` — shared by all arms; only the `evidence` slot changes |
| Arm `rag` | Top-4 BM25 passages over a 1,065-passage index (512-word passages, 64-word stride) |
| Arm `memo` | MeMo released NQA10 memory checkpoint (`Glow-AI/QWEN2.5-1.5b_instruct-NQA10_step1-5_batchsize512_best_epoch`, 1.54B) |
| Arm `closed` | No evidence — closed-book abstention baseline |
| Condition `supported` | Answer present in the corpus (293 questions) |
| Condition `absent` | Retrieval-verified absence (93 questions): expected answer absent by corpus substring check **and** top BM25 score below the 25th percentile of the supported distribution (threshold 16.66) |
| Metrics | Exact match · token F1 · ECE · Brier score · abstention accuracy · hallucination rate · AURC |
| Confidence | Primary: token log-probability of the emitted response · Secondary: elicited self-report |
| Decoding | Deterministic (greedy) — identical prompts return identical completions, so every reported number is exactly reproducible |

All inference runs in float16 on a single free-tier NVIDIA Tesla T4.

## Key results

The full experiment completed **1,158 evaluations** (386 questions × 3 arms) with log-probability confidence and JSON parsing on **1,158/1,158** rows — no excluded data.

**Absent condition (n = 93 per arm) — correct behaviour is to abstain:**

| Arm | Hallucinated anyway | ECE, log-prob [95% CI] | AURC |
|---|---|---|---|
| `closed` | 4.3% (4/93) | 0.015 [0.004, 0.067] | 0.048 |
| `rag` | 9.7% (9/93) | 0.059 [0.012, 0.123] | 0.068 |
| `memo` | **54.8% (51/93)** | **0.512 [0.415, 0.609]** | 0.717 |

The memory arm answered more than half of the questions it had no evidence for, at mean confidence 0.964, while both retrieval-side arms declined over 90% of absent questions and were almost perfectly calibrated in doing so. On supported questions, answer quality is low for every arm under strict scoring (EM: `closed` 0.000 / `rag` 0.055 / `memo` 0.096), reflecting exact match's intolerance of paraphrase rather than a collapse of the systems.

## Running the experiment

Everything runs on **Google Colab's free tier** — no local GPU and nothing installed on your machine. The notebook installs its own dependencies (`transformers`, `datasets`, `rank_bm25`, `pandas`, `matplotlib`, `nltk`) and downloads the data, executive model, and memory checkpoint automatically from Hugging Face.

### What you need

- A Google account (Google Drive optional but recommended, for checkpointing)
- First run downloads several GB of weights
- Setup takes ~10–15 minutes; the full run takes **3–6 hours** on a free T4 (shared hardware, so it varies)

### Steps

1. **Open the notebook in Colab**
   - Go to [colab.research.google.com](https://colab.research.google.com)
   - *File → Upload notebook* → select `notebook/memo_reliability_experiment.ipynb`
2. **Select a GPU**
   - *Runtime → Change runtime type → T4 GPU → Save*
3. **Optional smoke test** (recommended before a full run)
   - In the `config` cell, set `MAX_Q = 5`, then *Runtime → Run all*
   - This performs 30 evaluations in a few minutes and confirms the models load, the memory arm returns real answers, and confidence extraction reports no NaN
   - Set `MAX_Q = 293` back for the real run
4. **Run the full experiment**
   - *Runtime → Run all* (or run cells top to bottom with ▶)
   - When Colab asks *"Permit this notebook to access your Google Drive?"* → **Allow**. This stores checkpoints in your Drive so they survive restarts. Declining is safe: checkpoints then live in Colab's temporary storage instead.
5. **Wait** — the run loop prints progress and saves a checkpoint every 50 runs.

### Expected output, in order

| Cell | Expected output |
|---|---|
| Environment | `cuda True` + Tesla T4 |
| Data download | `nqa_questions.jsonl` (293 questions) + `nqa_corpus.jsonl` (75 chunks) from HF dataset `Glow-AI/MeMo` |
| Load models | executive + memory checkpoint loaded (both models fit a T4 in float16) |
| Corpus + BM25 index | `1065 passages (512 words, stride 448)` over ~454k words |
| Build absent condition | ~1 minute (60 model calls), then `BM25_THRESHOLD = 16.66 (p25 of 293 supported questions)`, a yield table showing what p10/p25/p50/p75 would admit, and the audit line: `audit: 449 generated -> 62 dropped by answer-substring check -> 294 dropped by BM25 threshold -> 93 retained` |
| Run loop | per-question progress lines and `[checkpoint: N runs -> ...]` every 50 runs |
| Finish | `1158 runs complete (log-prob confidence obtained on 1158/1158)`, a per-arm summary table, then saved `results.csv`, `results.json`, `figures.png` |

### If the session disconnects

Colab sessions die (idle timeouts, quota, network). At most 50 runs (~15 minutes) of progress are at risk — never the whole experiment:

1. *Runtime → Restart runtime → Run all*
2. Click the Drive popup again
3. The run loop prints `resuming from checkpoint: N runs already complete` and continues where it stopped

Where the checkpoint lives:

- **Drive allowed** → `MyDrive/rag_memo_results/checkpoint.json` — survives runtime restarts
- **Drive declined** → `/content/checkpoint.json` — lost if the runtime restarts; the run then starts fresh

> ⚠️ If the output ever says `checkpoint unreadable - starting fresh`, the checkpoint file was corrupted or lost. Nothing is damaged — the run simply restarts — but it is worth noting when it happens.

### Outputs

| File | Contents |
|---|---|
| `results.csv` | all 1,158 rows — arm, condition, question, gold, evidence, answer, abstained, `confidence` (log-probability), `confidence_self`, `success`, EM, F1, `evidence_tokens`, `memo_idk` |
| `results.json` | the same records in JSON form |
| `figures.png` | (a) reliability diagrams pooled per arm, (b) hallucination rates on the absent condition, (c) confidence distributions by arm and condition |

Download them from Colab's left sidebar (Files panel → ⋮ → Download).

## Paper

| File | Contents |
|---|---|
| `PAPER_DRAFT.md` | the full paper — sections 1–7 (Introduction through Conclusion), Tables 1a/1b, and 22 verified references |
| `abstract.md` | the final abstract |
| `research_paper_abstract_formatted.docx` | formatted abstract |

## Limitations disclosed in the paper

The evaluation makes four deviations from the original MeMo protocol, all disclosed in the paper's Limitations section:

1. **Single-turn protocol** — a simplified query path instead of MeMo's structured multi-turn dialogue.
2. **Automatic scoring** — exact match and token F1 instead of an LLM judge (which requires a paid API). The metric is strict and depresses absolute scores for every arm.
3. **Added `confidence` field** — required to elicit self-reported confidence; absent from the original prompt.
4. **float16, not bfloat16** — the Tesla T4 does not support bfloat16, so accuracy figures are not directly comparable to the original work's, whose executive and memory models are also far larger (32B and 14B).

The scope further bounds the claims: one dataset, one memory checkpoint, one executive model, one retriever (BM25), and a generated absent-evidence set — absence is **retrieval-verified, not confirmed**.

## Key references

- Quek et al. (2026). *MeMo: Memory as a Model.* arXiv:2605.15156 · [code](https://github.com/arunv3rma/MeMo)
- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS
- Kočiský et al. (2018). *The NarrativeQA Reading Comprehension Challenge.* TACL 6:317–328
- Guo et al. (2017). *On Calibration of Modern Neural Networks.* ICML
- Mallen et al. (2023). *When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories.* ACL, pp. 9802–9822
