"""Final submission check for the abstract document."""
from docx import Document
import re, os

EXPECTED_TITLE = ("Evaluating Retrieval-Augmented Generation and Model-Based Memory "
                  "Reliability Under Evidence Uncertainty: A Controlled Comparative Study")

doc = Document("research_paper_abstract_formatted.docx")
s = doc.sections[0]
paras = [p for p in doc.paragraphs if p.text.strip()]

title = paras[0].text.strip()
author_lines = [p.text.strip() for p in paras[1:5]]
heading = [p.text.strip() for p in paras if p.text.strip() == "ABSTRACT"]
body = next(p.text.strip() for p in paras if p.text.startswith("Retrieval-augmented"))
keywords = next((p.text.strip() for p in paras if p.text.startswith("Keywords")), "")

words = len(body.split())

checks = []


def chk(name, ok, detail=""):
    checks.append((name, ok, detail))


chk("Title matches locked title", title == EXPECTED_TITLE,
    "" if title == EXPECTED_TITLE else f"\n     got: {title}")

chk("ABSTRACT heading present", len(heading) == 1)

chk("Body word count 200-250", 200 <= words <= 250, f"got {words}")


fp = re.findall(r"\b(we|our|us|I|my|mine)\b", body, re.I)
chk("No first-person pronouns", not fp, f"found: {fp}" if fp else "")


chk("Reports main result (54.8 / 9.7 / 0.512 / 0.059)",
    all(x in body for x in ("54.8", "9.7", "0.512", "0.059")))
chk("Hypothesis outcome stated", "supporting the hypothesis" in body)
chk("Ends with 'guaranteed.'", body.rstrip().endswith("guaranteed."))
chk("'We conclude' absent", "we conclude" not in body.lower())

# placeholders
ph = [l for l in author_lines if l.startswith("[") and l.endswith("]")]
chk("4 author placeholders intact", len(ph) == 4,
    f"{len(ph)} found -> {ph}" if len(ph) != 4 else "")

# keywords
chk("Keywords present", bool(keywords) and keywords.lower().startswith("keywords"))

# page setup
chk("A4 page", round(s.page_width.cm, 1) == 21.0 and round(s.page_height.cm, 1) == 29.7,
    f"{s.page_width.cm:.1f} x {s.page_height.cm:.1f} cm")
chk("1 inch margins", round(s.top_margin.cm, 2) == 2.54 and round(s.left_margin.cm, 2) == 2.54)

# cross-file title consistency
md = open("abstract.md", encoding="utf-8").read()
chk("abstract.md title matches",
    EXPECTED_TITLE.replace(": ", ": *").split(":")[0] in md or EXPECTED_TITLE[:40] in md)

print("=" * 66)
print("FINAL SUBMISSION CHECK")
print("=" * 66)
all_ok = True
for name, ok, detail in checks:
    mark = "PASS" if ok else "FAIL"
    if not ok:
        all_ok = False
    print(f"  [{mark}] {name}")
    if detail:
        print(f"         {detail}")

print("=" * 66)
print("RESULT:", "READY TO SUBMIT" if all_ok else "FIX FAILURES ABOVE")
print("=" * 66)
print(f"\n  Title ({len(EXPECTED_TITLE.split())} words):")
print(f"    {EXPECTED_TITLE}")
print(f"\n  Abstract body: {words} words")
print(f"\n  Still TODO by hand:")
print(f"    1. Open research_paper_abstract_formatted.docx in Word")
print(f"    2. Replace {len(ph)} placeholders: {', '.join(ph)}")
print(f"    3. File > Export > PDF")
print(f"    4. Submit before 6 Dec 2026")
