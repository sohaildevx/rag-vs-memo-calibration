"""Validate PAPER_DRAFT.md sections: word counts, no first-person plural, citations present."""
import re

txt = open("PAPER_DRAFT.md", encoding="utf-8").read()

m3 = re.search(r"## 3\. Methodology(.*?)\n---", txt, re.S)
sec3 = m3.group(1)
m2 = re.search(r"## 2\. Related Work(.*?)\n---", txt, re.S)
sec2 = m2.group(1)


def wc(s):
    return len(s.split())


print(f"Related Work words : {wc(sec2)}")
print(f"Methodology words  : {wc(sec3)}")

for name, s in [("Related Work", sec2), ("Methodology", sec3)]:
    hits = re.findall(r"\b(we|our|ours|us)\b", s, re.I)
    print(f"{name}: first-person hits = {len(hits)} {hits if hits else ''}")

refs_block = txt[txt.index("## References"):]
ref_authors = set(re.findall(r"^\d+\.\s+([A-Z][A-Za-z]+)", refs_block, re.M))
ref_count = len(re.findall(r"^\d+\.\s", refs_block, re.M))
print(f"references listed: {ref_count}")

cited = set(re.findall(r"([A-Z][A-Za-z]+)(?: et al\.| and [A-Z][A-Za-z]+)? \((\d{4})\)", sec2 + sec3))
missing = sorted({a for a, y in cited if a not in ref_authors and a != "Qwen"})
print(f"cited authors: {sorted(a for a, y in cited)}")
print(f"cited-but-not-in-list: {missing if missing else 'NONE'}")

checks = {
    "449 candidates": "449" in sec3,
    "62 substring": "62 items" in sec3,
    "294 dropped": "294" in sec3,
    "93 retained": "93" in sec3,
    "threshold 16.66": "16.66" in sec3,
    "1065 passages": "1,065" in sec3,
    "293 supported": "293" in sec3,
    "386 total": "386" in sec3,
    "1158 evals": "1,158" in sec3,
    "k=4": "k* = 4" in sec3,
    "float16": "float16" in sec3,
    "single-turn": "single-turn" in sec3,
    "bootstrap 1000": "1,000 resamples" in sec3,
    "10 bins": "ten equal-width bins" in sec3,
    "formula exp": "exp(" in sec3,
    "retrieval-verified": "retrieval-verified absence, not confirmed absence" in sec3,
    "idk kept": "kept" in sec3 and "know" in sec3,
    "no LLM judge": "no LLM judge" in sec3,
    "AURC": "AURC" in sec3,
    "32768 window": "32,768" in sec3,
    "stride": "stride" in sec3,
}
bad = [k for k, v in checks.items() if not v]
print("number/claim checks:", "ALL PASS" if not bad else f"MISSING: {bad}")

# title consistency
title = "Evaluating Retrieval-Augmented Generation and Model-Based Memory Reliability Under Evidence Uncertainty: A Controlled Comparative Study"
print("title present:", title in txt)
