# PAPER DRAFT — running text

**Title (locked, identical across PDF / .docx / abstract.md / full paper):**

> Evaluating Retrieval-Augmented Generation and Model-Based Memory Reliability Under Evidence Uncertainty: A Controlled Comparative Study

Section order in the final paper: 1 Introduction · 2 Related Work · 3 Methodology · 4 Results · 5 Discussion · 6 Limitations · 7 Conclusion · References.
§1 Introduction is written **last** (after Results exist); §3 Methodology is written **after the 4 code fixes are applied**, so it describes the code that actually ran.

---

## 2. Related Work

Work on supplying language models with knowledge beyond their parameters falls into three strands: retrieval at inference time, memory encoded in parameters, and measuring whether a model's stated confidence is trustworthy. This study sits at the intersection of the second and third; the first provides the baseline.

**Retrieval-based knowledge injection.** Retrieval-augmented generation (RAG) passes passages fetched from an external index to the model at inference time (Lewis et al., 2020), keeping evidence outside the weights so that it retains provenance and can be replaced without retraining. Sparse lexical retrievers of the BM25 family remain standard practice (Robertson and Walker, 1994). The composition of the retrieved set matters in non-obvious ways: Cuconasu et al. (2024) find that the retriever's top-scoring passages which do not contain the answer can reduce end-to-end accuracy, while unrelated random passages can sometimes improve it, and Liu et al. (2024) show that accuracy depends on where in the context the useful passage is placed. Retrieval also changes *when* a model answers correctly. Kandpal et al. (2023) show that parametric knowledge is weakest for facts that occur rarely in pretraining text, and Mallen et al. (2023) report that retrieval helps most precisely on those long-tail questions — that is, in the regime where the model's own memory is least reliable.

**Model-based memory.** A second family moves evidence into parameters rather than an index: nearest-neighbour language models (Khandelwal et al., 2020), memory-augmented transformers (Wu et al., 2022), prompt and context compression (Chevalier et al., 2023), and trained memory modules such as HippoRAG (Gutiérrez et al., 2024), *From RAG to Memory* (Gutiérrez et al., 2025), Memory Decoder (Cao et al., 2025) and Cartridges (Eyuboglu et al., 2025). Quek et al. (2026) propose MeMo (Memory as a Model), which trains a separate, corpus-specific memory model that a larger executive model queries through structured multi-turn dialogue, replacing the retrieval index with a learned artefact. Because compression into parameters discards source and provenance, conflicts between stored knowledge and the query context are a known failure mode of this family (Xu et al., 2024).

**Calibration, uncertainty and abstention.** Guo et al. (2017) established that modern neural networks are systematically overconfident and that simple post-hoc rescaling fixes much of the gap, making calibration an expected evaluation axis rather than an optional one. For generative models, confidence can be read from token log-probabilities, from elicited self-report, or from distributional measures such as semantic entropy (Kuhn et al., 2023). A model that is calibrated can be asked to *abstain*: selective-prediction systems answer only where confidence is high and are scored by the risk–coverage trade-off (Xin et al., 2021; Varshney et al., 2022), and abstention has been proposed directly as a remedy for hallucination (Feng et al., 2024).

**Gap.** These strands have largely been studied apart. Calibration and abstention work evaluates a single model — usually with no evidence or with retrieved evidence — but does not treat the *memory paradigm* as the independent variable. Memory-model work, including MeMo, reports accuracy-style outcomes: MeMo uses uncertainty as a protocol mechanism (an uncertain-answer streak tracker, and discarding uncertain memory responses) but does not report calibration or abstention as evaluated results. To our knowledge, no published work evaluates calibration and abstention for memory-as-a-model. This study compares a retrieval-based arm and a model-based-memory arm under a shared executive model, in conditions where supporting evidence is either present or retrieval-verified absent.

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

**Verification log (4 Dec):** items 2, 9, 12 checked against publisher/arXiv records by search; items 1, 3, 4, 5, 7, 8, 10, 11, 14, 16, 18 extracted verbatim from the MeMo paper's own bibliography; item 6 checked against PMLR; item 13 read from the paper's title block (authors confirmed); items 15, 17 checked against ACL Anthology PDFs. **Nothing in this section is cited from memory.**
