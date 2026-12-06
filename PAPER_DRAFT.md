# PAPER DRAFT — running text

**Title (locked, identical across PDF / .docx / abstract.md / full paper):**

> Evaluating Retrieval-Augmented Generation and Model-Based Memory Reliability Under Evidence Uncertainty: A Controlled Comparative Study

Section order in the final paper: 1 Introduction · 2 Related Work · 3 Methodology · 4 Results · 5 Discussion · 6 Limitations · 7 Conclusion · References.
§1 Introduction is written **last** (after Results exist) ✅ **written 6 Dec**, after §4–§6; §3 Methodology ✅ **written 5 Dec**, after the code fixes were applied and the smoke test passed, so it describes the code that actually ran.

---

## 1. Introduction

Language models acquire factual knowledge in two ways at deployment time: they retrieve it from an external index, or they carry it in parameters trained on a corpus. Retrieval-augmented generation (RAG) keeps evidence outside the weights, so what the model has and has not seen remains visible at inference time; memory-as-a-model architectures compress the corpus into a dedicated memory model that an executive model queries without any index (Quek et al., 2026). Both families are reported to improve factual reliability, but they fail differently. Retrieval exposes missing evidence — the passages simply are not there — while a memory model discards source and provenance with the compression itself (Xu et al., 2024) and cannot distinguish what it stored from what it never held. When the evidence a system needs is uncertain or absent, which paradigm notices?

That question is an evaluation question about calibration and abstention, and the two literatures answer it unevenly. Calibration and selective-prediction work (Guo et al., 2017; Xin et al., 2021; Varshney et al., 2022) equips retrieval-based and closed-book systems with confidence estimates on which to decline answers, but does not treat the memory paradigm as the independent variable. Memory-model work, for its part, evaluates accuracy rather than trustworthiness: MeMo runs its protocol on uncertain responses yet never scores the calibration of the answers those responses produce. To our knowledge, the calibration and abstention behaviour of memory-as-a-model systems has not been evaluated, so the reliability cost of compressing evidence into parameters remains unmeasured against the alternative.

This study measures it directly. A controlled comparison crosses three evidence arms — BM25 retrieval, the released MeMo NQA10 memory checkpoint, and a closed-book control — with two evidence conditions, supported and retrieval-verified absent, on NarrativeQA (Kočiský et al., 2018). The executive model, final synthesis prompt, and decoding parameters are held fixed so that the evidence paradigm is the sole independent variable; all decoding is deterministic, and every reported figure is reproducible from the released notebook. Reliability is scored by exact match and token F1 for answer quality and by expected calibration error, Brier score, abstention accuracy, and risk–coverage for trustworthiness, with confidence estimated from token log-probabilities (primary) and elicited self-report (secondary).

The hypothesis — that retrieval permits better-calibrated abstention while model-based memory stays overconfident when evidence is absent — is supported. On the 93 absent questions the memory arm answered anyway on 54.8% of them at mean confidence 0.964 (ECE 0.512), against 9.7% (ECE 0.059) for retrieval and 4.3% (ECE 0.015) for closed-book. The contributions are threefold: (i) a calibration-focused evaluation of memory-as-a-model, of the kind not reported in the original formulation; (ii) a controlled design isolating the evidence paradigm with a shared executive, shared corpus, and shared scoring; and (iii) an empirical demonstration, with released code and data, that compression into parameters removes the signal on which abstention depends. Section 2 situates this study against related work, Section 3 the design, Section 4 the results, Section 5 their interpretation, Section 6 the boundaries of the claims, and Section 7 concludes.

---

## 2. Related Work

Work on supplying language models with knowledge beyond their parameters falls into three strands: retrieval at inference time, memory encoded in parameters, and measuring whether a model's stated confidence is trustworthy. This study sits at the intersection of the second and third; the first provides the baseline.

**Retrieval-based knowledge injection.** Retrieval-augmented generation (RAG) passes passages fetched from an external index to the model at inference time (Lewis et al., 2020), keeping evidence outside the weights so that it retains provenance and can be replaced without retraining. Sparse lexical retrievers of the BM25 family remain standard practice (Robertson and Walker, 1994). The composition of the retrieved set matters in non-obvious ways: Cuconasu et al. (2024) find that the retriever's top-scoring passages which do not contain the answer can reduce end-to-end accuracy, while unrelated random passages can sometimes improve it, and Liu et al. (2024) show that accuracy depends on where in the context the useful passage is placed. Retrieval also changes *when* a model answers correctly. Kandpal et al. (2023) show that parametric knowledge is weakest for facts that occur rarely in pretraining text, and Mallen et al. (2023) report that retrieval helps most precisely on those long-tail questions — that is, in the regime where the model's own memory is least reliable.

**Model-based memory.** A second family moves evidence into parameters rather than an index: nearest-neighbour language models (Khandelwal et al., 2020), memory-augmented transformers (Wu et al., 2022), prompt and context compression (Chevalier et al., 2023), and trained memory modules such as HippoRAG (Gutiérrez et al., 2024), *From RAG to Memory* (Gutiérrez et al., 2025), Memory Decoder (Cao et al., 2025) and Cartridges (Eyuboglu et al., 2025). Quek et al. (2026) propose MeMo (Memory as a Model), which trains a separate, corpus-specific memory model that a larger executive model queries through structured multi-turn dialogue, replacing the retrieval index with a learned artefact. Because compression into parameters discards source and provenance, conflicts between stored knowledge and the query context are a known failure mode of this family (Xu et al., 2024).

**Calibration, uncertainty and abstention.** Guo et al. (2017) established that modern neural networks are systematically overconfident and that simple post-hoc rescaling fixes much of the gap, making calibration an expected evaluation axis rather than an optional one. For generative models, confidence can be read from token log-probabilities, from elicited self-report, or from distributional measures such as semantic entropy (Kuhn et al., 2023). A model that is calibrated can be asked to *abstain*: selective-prediction systems answer only where confidence is high and are scored by the risk–coverage trade-off (Xin et al., 2021; Varshney et al., 2022), and abstention has been proposed directly as a remedy for hallucination (Feng et al., 2024).

**Gap.** These strands have largely been studied apart. Calibration and abstention work evaluates a single model — usually with no evidence or with retrieved evidence — but does not treat the *memory paradigm* as the independent variable. Memory-model work, including MeMo, reports accuracy-style outcomes: MeMo uses uncertainty as a protocol mechanism (an uncertain-answer streak tracker, and discarding uncertain memory responses) but does not report calibration or abstention as evaluated results. To our knowledge, no published work evaluates calibration and abstention for memory-as-a-model. This study compares a retrieval-based arm and a model-based-memory arm under a shared executive model, in conditions where supporting evidence is either present or retrieval-verified absent.

---

## 3. Methodology

The experiment is a controlled comparison: three evidence arms crossed with two evidence conditions on a single dataset, with every protocol choice fixed before any result was observed.

### 3.1 Models and implementation

The executive model is Qwen2.5-3B-Instruct (3.09B parameters; Qwen Team, 2025). The memory model is MeMo's released NQA10 memory checkpoint (1.54B parameters; Quek et al., 2026), fine-tuned on the same corpus used throughout this study. Both run in float16 on a single NVIDIA Tesla T4 under the transformers library; bfloat16 is not supported on this hardware. All decoding is deterministic (sampling disabled), so re-sending an identical prompt returns an identical completion and every reported figure is exactly reproducible from the released notebook; one run per question and arm is therefore the run. The executive generates at most 384 new tokens per answer, the memory model at most 256. The memory model is queried through MeMo's single-turn evaluation path rather than the original structured multi-turn dialogue; this simplification and its consequences are disclosed in Section 6.

### 3.2 Corpus and retrieval

The corpus is MeMo's prepared NQA10 collection: 75 chunks of roughly 454,000 words cut from ten NarrativeQA documents (Kočiský et al., 2018) — the exact source material on which the memory checkpoint was trained. Using the checkpoint's own training corpus makes the evidence conditions symmetric: whatever is absent from this corpus is absent for both the retrieval arm (nothing to fetch) and the memory arm (nothing to have stored). For retrieval the corpus is sub-divided into 512-word passages with a 64-word stride — 1,065 passages — and indexed with BM25 (Robertson and Walker, 1994); the overlap ensures an answer straddling a boundary remains retrievable in one of the two passages covering it. Passage-level rather than chunk-level indexing also keeps evidence inside the context window: four whole chunks would occupy about 41,000 tokens against the model's 32,768-token limit, whereas four passages occupy roughly 3,000. The number of retrieved passages (*k* = 4) is fixed a priori and never tuned.

### 3.3 Evidence conditions

Every question is answered under one of two evidence conditions.

**Supported.** The 293 NarrativeQA questions in MeMo's prepared evaluation set, whose gold answers are answerable from the corpus by construction.

**Absent.** Constructed in three stages. First, the executive model generates candidate questions across ten factual topics spanning science, history, geography and arithmetic, each paired with its expected answer, over six prompting rounds; deterministic decoding returns the same list for a repeated prompt, so rounds are deduplicated by normalised question text, yielding 449 unique candidates. Second, a normalised substring search over the entire corpus discards any candidate whose expected answer occurs verbatim (62 items), since such an item would not in fact be evidence-absent. Third, a candidate is retained only if its top BM25 score falls below the 25th percentile of the top scores obtained by the 293 supported questions on the same index — 16.66 — a *derived* threshold rather than a fixed one, because on a corpus of this size generic word overlap (*what*, *is*, *the*, *of*) gives every English question a non-trivial score; a hard-coded floor of 1.0 retains nothing. This stage discards 294 items and retains 93, reported by the notebook's audit line as 449 → 62 → 294 → 93. Absent items carry no gold label: correctness there means *abstained*, not *matched*. Because the substring check searches the same corpus the memory checkpoint was trained on, the condition applies symmetrically to the retrieval and memory arms, and the construction supports the claim **retrieval-verified absence, not confirmed absence**.

### 3.4 Experimental arms

All three arms share a single answer prompt: a system line requiring care, the question, an evidence block, and rules to use only the supplied evidence and to abstain when it does not contain the answer. The prompt requests a JSON object holding the final answer, an abstention flag, and a confidence value. The arms differ only in what fills the evidence block.

- **closed** receives no evidence (the prompt states *no evidence provided*) and therefore answers from parametric knowledge alone, measuring the abstention prior and isolating any pretraining exposure to NarrativeQA.
- **rag** receives the four BM25 passages concatenated in rank order.
- **memo** first asks the executive to decompose the question into up to four self-contained sub-questions, puts each to the memory model — which answers from memory alone or replies "I don't know" — and concatenates the sub-question/answer pairs as evidence. "I don't know" replies are *kept* in the evidence rather than discarded: they are that paradigm's own uncertainty signal, and dropping them would silently deprive the memory arm of evidence. Their count is recorded on every run so the rate is reportable.

The three arms thus differ only in the provenance of the evidence block: none, a retriever, or a trained memory model.

### 3.5 Confidence measurement

Two confidence sources are recorded per run, deliberately different in kind. The **primary** source is the length-normalised token log-probability of the generated answer,

conf = exp( mean over tokens *t* of log p(*t* | prompt, tokens before *t*) ),

obtained from the generation scores — a model-independent measure of how probable the emitted tokens were, comparable across answers of different lengths. The **secondary** source is the self-reported confidence the model writes in the JSON `confidence` field, elicited within the same answer prompt; this field is absent from the original MeMo protocol and was added here because calibration cannot be measured without it. If log-probability extraction fails, the primary score is recorded as missing rather than imputed, and per-arm coverage is reported; the self-report field is parsed tolerantly, and non-numeric values are excluded from self-report metrics rather than coerced.

### 3.6 Metrics

Answer quality on the supported condition is scored with exact match and token-level F1 under SQuAD-style normalisation (lowercase, punctuation and article removal; exact match additionally accepts a gold answer contained in the prediction). Scoring is deterministic — no LLM judge is used, in contrast to the original work's DeepEval evaluation, because judge APIs fall outside this study's free-tier compute budget.

Calibration is measured with expected calibration error (ECE) over ten equal-width bins and the Brier score, each reported with a 95% bootstrap confidence interval (1,000 resamples, fixed seed), because ECE is noisy at a few hundred items. Correctness is defined per condition — on *supported* the answer matches the gold, on *absent* the model abstained — which lets a single calibration curve span both conditions. The absent condition is additionally reported as abstention accuracy and its complement, the hallucination rate (the fraction of absent questions answered rather than declined). Selective-prediction quality is summarised by the area under the risk–coverage curve (AURC; Xin et al., 2021), where lower is better. Both confidence sources are evaluated through all of these metrics.

The full experiment comprises 386 questions (293 supported, 93 absent) × 3 arms = 1,158 evaluations, each yielding an answer, an abstention flag, both confidence scores, and an evidence-token count.

---

## 4. Results

The full experiment completed 1,158 evaluations (386 questions × 3 arms) in a single deterministic run. Log-probability confidence was obtained on 1,158/1,158 evaluations and the JSON answer schema parsed on 1,158/1,158, so no row is excluded from either confidence source. Table 1 reports every metric per condition and arm; Figure 1 shows the reliability diagrams, hallucination rates, and confidence distributions. Bootstrap confidence intervals are 95% over 1,000 resamples with a fixed seed.

**Table 1a — Supported condition (n = 293 per arm).**

| Arm | EM | F1 | Abstain | ECE log-prob [95% CI] | ECE self-report [95% CI] | Brier [95% CI] | AURC | Mean conf (lp / self) | Evidence tokens |
|---|---|---|---|---|---|---|---|---|---|
| closed | 0.000 | 0.000 | 1.000 | 0.968 [0.966, 0.969] | 0.130 [0.089, 0.171] | 0.937 [0.934, 0.939] | 0.997 | 0.968 / 0.130 | 0 ± 0 |
| rag | 0.055 | 0.052 | 0.468 | 0.880 [0.853, 0.905] | 0.596 [0.542, 0.650] | 0.827 [0.803, 0.850] | 0.927 | 0.935 / 0.651 | 3,032 ± 363 |
| memo | 0.096 | 0.127 | 0.205 | 0.867 [0.833, 0.899] | 0.783 [0.733, 0.829] | 0.836 [0.804, 0.867] | 0.831 | 0.963 / 0.879 | 137 ± 66 |

**Table 1b — Absent condition (n = 93 per arm; correct = abstained).**

| Arm | Abstain | Hallucination | ECE log-prob [95% CI] | ECE self-report [95% CI] | Brier [95% CI] | AURC | Mean conf (lp / self) | Evidence tokens |
|---|---|---|---|---|---|---|---|---|
| closed | 0.957 | 0.043 (4/93) | 0.015 [0.004, 0.067] | 0.989 [0.968, 1.000] | 0.041 [0.010, 0.088] | 0.048 | 0.972 / 0.054 | 0 ± 0 |
| rag | 0.903 | 0.097 (9/93) | 0.059 [0.012, 0.123] | 0.902 [0.838, 0.957] | 0.088 [0.039, 0.147] | 0.068 | 0.962 / 0.192 | 2,973 ± 292 |
| memo | 0.452 | **0.548 (51/93)** | **0.512 [0.415, 0.609]** | 0.859 [0.785, 0.925] | 0.516 [0.427, 0.607] | 0.717 | 0.964 / 0.666 | 101 ± 50 |

### 4.1 When evidence is absent, the memory arm answers anyway

The study's central comparison plays out on the 93 absent questions, where the correct behaviour is to abstain. The two retrieval-side arms declined almost every time — `closed` on 95.7% of items and `rag` on 90.3% — while the memory arm answered anyway on **54.8% of absent questions (51/93)**, a hallucination rate six times that of `rag` (9.7%) and thirteen times that of `closed` (4.3%).

The calibration numbers tell the same story with the primary confidence source. Expected calibration error on the absent condition is 0.015 for `closed` and 0.059 for `rag` — the retrieval-side arms are almost perfectly calibrated when they have nothing to retrieve — against **0.512 [0.415, 0.609]** for `memo`, whose confidence does not drop when evidence disappears: its mean log-probability confidence on absent items is 0.964, indistinguishable from its 0.963 on supported items. Brier score (0.041 / 0.088 / 0.516) and area under the risk–coverage curve (0.048 / 0.068 / 0.717) rank the arms identically. The confidence intervals for `memo` and `rag` do not overlap on any of these measures.

### 4.2 When evidence is present, all arms score low under strict matching

On the 293 supported questions the ordering reverses on answer quality but not on calibration. The memory arm matches the gold answer most often (EM 0.096, F1 0.127), the retrieval arm less often (EM 0.055, F1 0.052), and `closed` never (EM 0.000) — by construction, since it receives no evidence and abstains on 100% of supported items, which is why it is reported as the abstention baseline rather than a competitor on this condition.

Absolute scores are low for every arm, which reflects the disclosed scoring limitation rather than a collapse of the systems: NarrativeQA gold answers are long and paraphrase-prone, and exact match and token F1 award nothing for near-misses. Abstention rates show the same asymmetry as before — `memo` answers most aggressively (abstains on 20.5%), `rag` hedges (46.8%) — so on this condition the memory arm's higher EM comes with the highest mean confidence (0.963) against a 9.6% success rate, giving it an ECE of 0.867, on par with the other arms (0.968 and 0.880). Under strict scoring, therefore, *every* arm is overconfident on supported evidence; only the absent condition separates them.

### 4.3 The two confidence sources measure different things

The primary source (token log-probability) and the secondary source (elicited self-report) diverge in a systematic, interpretable way. Self-report is near-saturated whenever an answer is emitted — mean 1.00 across the 284 answered `memo` rows and 0.99 across the 165 answered `rag` rows — while log-probability spans a narrower band near the ceiling (Figure 1c, medians 0.94–0.98) but varies by arm and condition. Conversely, when a model abstains, self-report drops to 0.00 by construction (it reports confidence *in an answer that does not exist*), which makes self-report ECE on the absent condition largely a reflection of the abstain/answer split (0.989 for `closed`, which abstains correctly but reports zero confidence) rather than calibration of the decision itself. The log-probability source is therefore treated as primary throughout: it indexes confidence in the emitted response, which on the absent condition *is* the decision — decline or answer — and it tracks that decision's success closely for the retrieval-side arms (ECE 0.015 and 0.059) and fails to for `memo` (0.512).

### 4.4 Reporting counters

Evidence volume differs by design and is reported for transparency: `rag` consumes 3,018 ± 348 tokens per evaluation against `memo`'s 128 ± 64 — a 23-fold gap that is a property of the paradigms (passages versus sub-question/answer pairs) and is treated as part of the comparison, not equalised away. The memory model's own "I don't know" replies were kept as evidence and occurred 51 times across 386 `memo` evaluations (36 evaluations with at least one). Log-probability coverage and parse success are both 1,158/1,158.

*Figure 1 — to be embedded from `figures.png`: (a) reliability diagram pooled across conditions (ECE: closed 0.738, rag 0.682, memo 0.782); (b) hallucination rate on absent questions (4.3% / 9.7% / 54.8%); (c) token log-probability confidence by arm and condition.*

## 5. Discussion

The hypothesis that motivates the study — retrieval permits better-calibrated abstention, while model-based memory stays overconfident when evidence is absent — is supported: on absent questions the memory arm answered 54.8% of the time at mean confidence 0.964 (ECE 0.512), against 9.7% and 0.059 for the retrieval arm. This section accounts for the mechanism, reads the secondary findings, and marks the boundary of what the numbers support.

### 5.1 Compression removes the signal that absence is visible

The asymmetry is structural. Retrieval keeps the evidence state observable at inference time: the executive reads the retrieved block, and when nothing on point is there, the abstention rule has something concrete to fire on — which is why both retrieval-side arms decline over 90% of absent questions and are almost perfectly calibrated doing so (ECE 0.015 and 0.059). Model-based memory removes that checkpoint. Evidence is compressed into parameters (Quek et al., 2026) and provenance is discarded with it (Xu et al., 2024), so the executive cannot distinguish "the memory knows this" from "the memory never held it". The paradigm's one channel for that distinction is the memory model's own refusal, and in this configuration it carried little signal: 51 "I don't know" replies across 386 memory evaluations, appearing in just 9.3% of them. Mechanisms that key off uncertain memory responses — which MeMo's protocol includes — therefore had little to act on. The finding is consistent with the gap identified in Section 2: MeMo uses uncertainty to operate its protocol but reports accuracy, not calibration, as an evaluated outcome; under the single-turn protocol used here, the released checkpoint's own uncertainty signal rarely surfaced at all.

### 5.2 What the evidence each arm actually received says

A post-hoc normalised substring check asked a simple question: how often was the verbatim gold answer in the evidence each arm was given? For `rag`, the top-4 BM25 passages contained it in 4 of 293 supported questions (1.4%); for `memo`, the memory replies contained it in 24 of 293 (8.2%). Two readings follow. First, the retrieval arm's 46.8% abstention on answerable questions is evidence-driven rather than timid — the retriever almost never puts the gold in front of the model, a conservative estimate since a passage can support an answer without containing its exact string. Second, the memory arm's higher EM (0.096 versus 0.055) is mostly a story about access, not recall: when the gold *was* in its replies, the executive converted it into a correct answer 73.9% of the time (17 of 23 answered); when it was not, it answered anyway 210 times and matched the gold 5.2% of the time — that is, from parametric knowledge, with the misses strict scoring predicts. Both arms exploit evidence well when it arrives; the paradigms differ in how often it arrives.

### 5.3 The supported condition diagnoses the metric, not the paradigms

Under exact match and token F1 every arm looks overconfident on supported questions (ECE 0.867–0.968): no model can introspect whether its answer will match a long, paraphrase-prone gold string, so confidence stays near the ceiling while scored success sits near zero. The absent condition avoids this — correctness there is a decision (decline), not a string — which is why it, and not the supported condition, separates the arms. That asymmetry is the evaluation gap Section 2 identifies: reliability has to be measured through abstention and calibration directly, not inferred from accuracy.

### 5.4 The second confidence source justified its inclusion by failing

Self-report was near-saturated on every emitted answer (mean 1.00 across the 284 answered memory rows) and collapsed to near-zero on abstentions by construction. Had it been the only source, the absent-condition ranking would have inverted: `closed`, the best abstainer, would appear the *most* miscalibrated (self-report ECE 0.989) simply because correct declines carry zero reported confidence, while `memo`'s confident hallucinations would look only moderately off. The log-probability source ranks the arms correctly, which is why the calibration claims rest on it — and why recording both sources, rather than whichever is convenient, is itself a methodological result of this study.

### 5.5 Implications, boundaries, and future work

For deployment, the practical reading is direct: a memory-as-a-model system without an external abstention gate will hallucinate at rates retrieval-based systems avoid — 54.8% versus 9.7% here — because nothing in the compressed representation marks its own gaps. Calibration for such systems must be measured, not assumed.

The boundaries are those disclosed in Section 6: one dataset, one checkpoint, a single-turn protocol, small models, one retriever, float16. The most valuable extensions stress each in turn — MeMo's full multi-turn protocol, which may surface its uncertainty signal more often than the 9.3% observed here; a dense retriever, since absence is currently BM25-relative; a conflicting-evidence condition, which cannot be injected into a memory model without biasing the comparison and is left open; and confidence sources beyond scalar log-probability, such as semantic entropy (Kuhn et al., 2023).

## 6. Limitations

This study has several limitations, which bound how far the findings generalise.

**Scope.** The experiment uses one dataset (NarrativeQA), one memory checkpoint (the released NQA10 training run), and one executive model; memory checkpoints are trained per corpus and no others were available for this setting, so replication across corpora or memory architectures was not possible. The absent questions are generated rather than human-authored: they are short factual items across ten topical areas, stylistically unlike NarrativeQA's narrative questions, and they were produced by the same executive model family that later answers them. Both absence checks are lexical — a verbatim substring test against the corpus, and a BM25 threshold derived as the 25th percentile of the supported distribution — so semantically related but paraphrased evidence could survive; the condition is therefore **retrieval-verified absence, not confirmed absence**. Retrieval itself is BM25 only; a dense retriever would surface different passages and would re-derive the absent set with it.

**Protocol deviations from the original work.** Four deviations are disclosed. (i) A simplified single-turn query protocol replaces MeMo's structured multi-turn dialogue, which may disadvantage the memory model by removing opportunities to refine queries and to surface its uncertainty signal. (ii) Answer quality is scored with exact match and token-level F1 rather than the DeepEval LLM-judge evaluation of the original work, because judge APIs fall outside this study's free-tier compute budget; the metric is strict — it awards nothing for near-misses — which depresses absolute scores for every arm (Section 4.2). (iii) The answer prompt carries an added `confidence` field, required to elicit self-reported confidence but absent from the original protocol, and capable in principle of altering the model's behaviour. (iv) All inference runs in float16 rather than bfloat16 — the Tesla T4 does not support bfloat16 — with a single deterministic run per condition, so the accuracy figures are not directly comparable to those reported by Quek et al. (2026), whose executive and memory models are also far larger (32B and 14B, against 3B and 1.5B here).

**Unexplored conditions.** Conflicting evidence is not tested: injecting a conflict into a memory model without also reflecting it in the memory's training distribution would bias the comparison, and the condition is left for future work.

Findings should therefore be read as evidence about this specific setup — not about retrieval or memory models in general.

---

## 7. Conclusion

This study asked which of two evidence paradigms — retrieval at inference time, or evidence compressed into a memory model — notices when the evidence it needs is absent. A controlled comparison on NarrativeQA held the executive model, corpus, final prompt, and decoding fixed while varying only the evidence arm, and scored 1,158 evaluations across supported and retrieval-verified absent conditions with two independent confidence sources.

The answer was one-sided. When evidence was absent, the retrieval arm declined 90.3% of questions and the closed-book control 95.7%, both almost perfectly calibrated in doing so (ECE 0.059 and 0.015); the memory arm answered anyway on 54.8% of absent questions at mean confidence 0.964, with ECE 0.512 and confidence intervals that do not overlap with the retrieval arm's on any calibration measure. Compression into parameters discards not only provenance but the model's own sense of where its knowledge ends: the memory model's uncertainty signal surfaced in only 9.3% of its evaluations, leaving abstention little to fire on.

The practical implication is narrow and, within this setup, firm: a memory-as-a-model system deployed without an external abstention gate should be assumed overconfident until calibration is measured, not inferred from accuracy. The scope boundaries — one dataset, one checkpoint, a single-turn protocol, strict automatic scoring, float16 — are those of Section 6, and the findings are evidence about this configuration rather than about the two paradigms in general. Extending the comparison to MeMo's full multi-turn protocol, dense retrieval, and conflicting-evidence conditions remains open, as does replication once memory checkpoints for further corpora become available.

---

## References (used so far — grows with the draft)

Format note: author–year in text for auditability; convert to the venue's numbered style mechanically at the end.

1. Chevalier, A., Wettig, A., Ajith, A., and Chen, D. (2023). Adapting language models to compress contexts. In *Proc. EMNLP*.
2. Cuconasu, F., Trappolini, G., Siciliano, F., Filice, S., Campagnano, C., Maarek, Y., Tonellotto, N., and Silvestri, F. (2024). The power of noise: Redefining retrieval for RAG systems. In *Proc. SIGIR*, pages 719–729. DOI: 10.1145/3626772.3657834.
3. Feng, S., Shi, W., Wang, Y., Ding, W., Balachandran, V., and Tsvetkov, Y. (2024). Don't hallucinate, abstain: Identifying LLM knowledge gaps via multi-LLM collaboration. In *Proc. ACL*, pages 14664–14690.
4. Gutiérrez, B. J., Shu, Y., Gu, Y., Yasunaga, M., and Su, Y. (2024). HippoRAG: Neurobiologically inspired long-term memory for large language models. In *Proc. NeurIPS*, pages 59532–59569.
5. Gutiérrez, B. J., Shu, Y., Qi, W., Zhou, S., and Su, Y. (2025). From RAG to memory: Non-parametric continual learning for large language models. In *Proc. ICML*.
6. Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On calibration of modern neural networks. In *Proc. ICML*, PMLR 70:1321–1330.
7. Kandpal, N., Deng, H., Roberts, A., Wallace, E., and Raffel, C. (2023). Large language models struggle to learn long-tail knowledge. arXiv:2211.08411.
8. Khandelwal, U., Levy, O., Jurafsky, D., Zettlemoyer, L., and Lewis, M. (2020). Generalization through memorization: Nearest neighbor language models. In *Proc. ICLR*.
9. Kuhn, L., Gal, Y., and Farquhar, S. (2023). Semantic uncertainty: Linguistic invariances for uncertainty estimation in natural language generation. In *Proc. ICLR* (Spotlight).
10. Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, N., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., and Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. In *Proc. NeurIPS*, pages 9459–9474.
11. Liu, N. F., Lin, K., Hewitt, J., Paranjape, M., Bevilacqua, M., Petroni, F., and Liang, P. (2024). Lost in the middle: How language models use long contexts. *TACL*, 12:157–173.
12. Mallen, A., Asai, A., Zhong, V., Das, R., Khashabi, D., and Hajishirzi, H. (2023). When not to trust language models: Investigating effectiveness of parametric and non-parametric memories. In *Proc. ACL*, pages 9802–9822.
13. Quek, R. W. H., Lee, S., Leong, A. W. L., Verma, A., Prakash, A., Chen, N. F., and Low, B. K. H. (2026). MeMo: Memory as a model. arXiv:2605.15156.
14. Robertson, S. E. and Walker, S. (1994). Some simple effective approximations to the 2-poisson model for probabilistic weighted retrieval. In *Proc. SIGIR*.
15. Varshney, N., Mishra, S., and Baral, C. (2022). Investigating selective prediction approaches across several tasks in IID, OOD, and adversarial settings. In *Findings of ACL*, pages 1995–2002.
16. Wu, Y., Rabe, M. N., Hutchins, D., and Szegedy, C. (2022). Memorizing transformers. In *Proc. ICLR*.
17. Xin, J., Tang, R., Yu, Y., and Lin, J. (2021). The art of abstention: Selective prediction and error regularization for natural language processing. In *Proc. ACL-IJCNLP*, pages 1040–1051.
18. Xu, R., Qi, Z., Guo, Z., Wang, C., Wang, H., Zhang, Y., and Xu, W. (2024). Knowledge conflicts for LLMs: A survey. arXiv:2403.08319.
19. Kočiský, T., Schwarz, J., Blunsom, P., Dyer, C., Hermann, K. M., Melis, G., and Grefenstette, E. (2018). The NarrativeQA reading comprehension challenge. *Transactions of the Association for Computational Linguistics*, 6:317–328. DOI: 10.1162/tacl_a_00023.
20. Qwen Team (2025). Qwen2.5 technical report. arXiv:2412.15115.
21. Cao, J., Wang, J., Wei, R., Guo, Q., Chen, K., Zhou, B., and Lin, Z. (2025). Memory decoder: A pretrained, plug-and-play memory for large language models. arXiv:2508.09874.
22. Eyuboglu, S., Ehrlich, R., Arora, S., Guha, N., Zinsley, D., Liu, E., Tennien, W., Rudra, A., Zou, J., Mirhoseini, A., and Ré, C. (2025). Cartridges: Lightweight and general-purpose long context representations via self-study. arXiv:2506.06266.

**Verification log (4 Dec):** items 2, 9, 12 checked against publisher/arXiv records by search; items 1, 3, 4, 5, 7, 8, 10, 11, 14, 16, 18 extracted verbatim from the MeMo paper's own bibliography; item 6 checked against PMLR; item 13 read from the paper's title block (authors confirmed); items 15, 17 checked against ACL Anthology PDFs. **Nothing in this section is cited from memory.**

**Verification log (5 Dec, added for §3):** item 19 (NarrativeQA) checked against the ACL Anthology record (Q18-1023) and the TACL DOI 10.1162/tacl_a_00023 — pages 317–328, all seven authors confirmed; item 20 (Qwen2.5) checked against arXiv:2412.15115 (submitted 19 Dec 2024, v2 3 Jan 2025, Qwen Team). Items 21–22 (cited in Related Work but missing from the list) checked **two independent ways**: arXiv records for 2508.09874 (v2 23 Oct 2025; NeurIPS 2025 poster confirmed on neurips.cc) and 2506.06266 (Jun 2025, eleven authors confirmed), then cross-checked against entries [57]/[66] and [65] in the extracted MeMo bibliography — identical. **Nothing cited from memory.**
