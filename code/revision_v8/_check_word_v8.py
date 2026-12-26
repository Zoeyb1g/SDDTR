# -*- coding: utf-8 -*-
"""Word COM read-only checks for both docx variants."""
import os
import pythoncom
import win32com.client

OU = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(OU, "paper")
DOCS = [("MAIN", os.path.join(PAPER, "SDDTR_B类修订稿_v1.docx")),
        ("PLAIN", os.path.join(PAPER, "面向科学探究的自适应支架决策_普通Word版.docx"))]

pythoncom.CoInitialize()
word = win32com.client.DispatchEx("Word.Application")
word.Visible = False
word.DisplayAlerts = 0
fails = []
try:
    for label, path in DOCS:
        d = word.Documents.Open(path, ReadOnly=True, AddToRecentFiles=False, Visible=False)
        try:
            pages = d.ComputeStatistics(2)
            words = d.ComputeStatistics(0)
            chars = d.ComputeStatistics(3)
            print("\n===", label, "pages", pages, "words", words, "chars", chars)

            # REF fields
            refs = []
            for f in d.Fields:
                if f.Type == 3:  # wdFieldRef
                    refs.append(f)
            codes = [f.Code.Text for f in refs]
            results = [f.Result.Text.strip() for f in refs]
            sup = [f.Result.Font.Superscript for f in refs]
            print("REF fields", len(refs), "all numeric results",
                  all(r.isdigit() for r in results),
                  "all superscript", all(s == -1 for s in sup),
                  "codes sample", codes[0].strip()[:40])
            if len(refs) != 57:
                fails.append(label + " REF count %d" % len(refs))
            if not all(r.isdigit() for r in results):
                bad = [r for r in results if not r.isdigit()][:5]
                fails.append(label + " REF results not numeric %s" % bad)
            if not all(s == -1 for s in sup):
                bad = [results[i] for i, s in enumerate(sup) if s != -1][:5]
                fails.append(label + " REF not superscript %s" % bad)

            # reference list labels
            labels = []
            first_ref = None
            nlist = 0
            for p in d.Paragraphs:
                lf = p.Range.ListFormat
                if lf.ListType != 0:
                    nlist += 1
                    ls = lf.ListString.strip()
                    labels.append(ls)
                    if first_ref is None:
                        first_ref = (ls, p.Range.Text.strip()[:30])
            expect = ["[%d]" % i for i in range(1, 51)]
            print("numbered paras", nlist, "labels head", labels[:3], "tail", labels[-2:],
                  "first", first_ref)
            if labels != expect:
                fails.append(label + " labels mismatch n=%d" % len(labels))

            # footer page fields
            page_fields = []
            for sec in d.Sections:
                for fi in (1, 2, 3):
                    try:
                        fo = sec.Footers(fi)
                    except Exception:
                        continue
                    if fo.Exists:
                        for f in fo.Range.Fields:
                            if f.Type == 33:  # wdFieldPage
                                page_fields.append((fi, f.Result.Text.strip()))
            print("footer PAGE fields", page_fields)
            if not page_fields or page_fields[0][1] != "1":
                fails.append(label + " footer page field %s" % page_fields)

            # Normal style (localized name differs; use wdStyleNormal = -1)
            st = d.Styles(-1)
            print("Normal size", st.Font.Size, "line rule", st.ParagraphFormat.LineSpacingRule,
                  "line", st.ParagraphFormat.LineSpacing)
            if abs(st.Font.Size - 10.5) > 0.01:
                fails.append(label + " Normal size %s" % st.Font.Size)

            # headings by outline level
            heads = [p.Range.Text.strip() for p in d.Paragraphs if 1 <= p.OutlineLevel <= 3]
            print("headings", len(heads), heads[:3], heads[-2:])
            if len(heads) < 25:
                fails.append(label + " heading count %d" % len(heads))
        finally:
            d.Close(0)
finally:
    word.Quit()
    pythoncom.CoUninitialize()

print("\nFAILS:", fails if fails else "none")
