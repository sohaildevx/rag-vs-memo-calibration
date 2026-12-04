from docx import Document
d = Document("research_paper_abstract_formatted.docx")
s = d.sections[0]
print("page  :", round(s.page_width.cm, 1), "x", round(s.page_height.cm, 1),
      "cm | margins", round(s.top_margin.cm, 2), "cm")
print("paras :", len(d.paragraphs))
for i, p in enumerate(d.paragraphs):
    t = p.text
    if not t:
        continue
    bold = any(r.bold for r in p.runs)
    sz = next((r.font.size.pt for r in p.runs if r.font.size), None)
    flag = "B" if bold else "-"
    print("  [%2d] %4spt %s %s" % (i, sz, flag, t[:70]))
