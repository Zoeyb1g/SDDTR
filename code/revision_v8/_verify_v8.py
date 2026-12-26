# -*- coding: utf-8 -*-
"""Read-only comprehensive verification for both docx variants."""
import os
import re
import json
import sys
import zipfile
import hashlib

import docx
from docx import Document
from docx.oxml.ns import qn
from lxml import etree

OU = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(OU, "paper")
MAIN = os.path.join(PAPER, "SDDTR_B类修订稿_v1.docx")
PLAIN = os.path.join(PAPER, "面向科学探究的自适应支架决策_普通Word版.docx")
PDF = os.path.join(PAPER, "SDDTR_B类修订稿_v1.pdf")

sys.path.insert(0, OU)
import build_new_paper as B  # noqa: E402

ok = []
bad = []


def check(name, cond, detail=""):
    (ok if cond else bad).append(name + ((" | " + detail) if detail and not cond else ""))
    print(("PASS " if cond else "FAIL ") + name + ((" | " + detail) if detail and not cond else ""))


def all_texts(doc):
    """Body + table cell paragraph texts, in document order."""
    out = []
    for p in doc.paragraphs:
        out.append(p.text)
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    out.append(p.text)
    return out


def para_texts(doc):
    return [p.text for p in doc.paragraphs]


def xml_of(path, member):
    with zipfile.ZipFile(path) as z:
        return z.read(member)


T, fs, pt = B.load_tokens()
_src = "".join(open(os.path.join(PAPER, fn), encoding="utf-8").read()
               for fn in ("ms_01.md", "ms_02.md", "ms_03.md", "ms_04.md"))
_src = re.sub(r"\$[^$\n]+\$", "", _src)
USED_TOKENS = sorted(set(re.findall(r"(?<!\{)\{([A-Za-z0-9_.]+)\}(?!\})", _src)))

for label, path in (("MAIN", MAIN), ("PLAIN", PLAIN)):
    print("\n=== %s ===" % label)
    doc = Document(path)
    body_texts = para_texts(doc)
    alltxt = "\n".join(all_texts(doc))
    figtxt = "\n".join(body_texts)

    # ---- sections / page setup ----
    check(label + " single section", len(doc.sections) == 1, str(len(doc.sections)))
    s = doc.sections[0]
    check(label + " A4 size", abs(s.page_width.cm - 21.0) < 0.02 and abs(s.page_height.cm - 29.7) < 0.02,
          "%.2f x %.2f" % (s.page_width.cm, s.page_height.cm))
    check(label + " margins", abs(s.left_margin.cm - 3.0) < 0.02 and abs(s.right_margin.cm - 3.0) < 0.02
          and abs(s.top_margin.cm - 2.54) < 0.02 and abs(s.bottom_margin.cm - 2.54) < 0.02)

    # ---- fields / bookmarks / numbering ----
    z = zipfile.ZipFile(path)
    docxml = etree.fromstring(z.read("word/document.xml"))
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    instr = [e.text or "" for e in docxml.iter(W + "instrText")]
    n_ref = sum(1 for t in instr if t.strip().startswith("REF "))
    n_page = sum(1 for t in instr if t.strip() == "PAGE")
    check(label + " 57 REF fields", n_ref == 57, str(n_ref))
    check(label + " no PAGE field in body", n_page == 0, str(n_page))

    bms = [e.get(W + "name") for e in docxml.iter(W + "bookmarkStart")]
    ref_bms = [b for b in bms if b and b.startswith("ref_")]
    check(label + " 50 ref bookmarks", len(ref_bms) == 50 and len(set(ref_bms)) == 50, str(len(ref_bms)))
    check(label + " bookmark ids unique", len(bms) == len(set(bms)))

    numxml = etree.fromstring(z.read("word/numbering.xml"))
    ref_numids = set()
    for num in numxml.iter(W + "num"):
        aid = num.find(W + "abstractNumId").get(W + "val")
        for ab in numxml.iter(W + "abstractNum"):
            if ab.get(W + "abstractNumId") == aid:
                lv = ab.find(W + "lvl")
                lt = lv.find(W + "lvlText") if lv is not None else None
                if lt is not None and lt.get(W + "val") == "[%1]":
                    ref_numids.add(num.get(W + "numId"))
    check(label + " [n] numbering def found", ref_numids == {"10"} or len(ref_numids) == 1, str(ref_numids))
    ref_paras = []
    for p in doc.paragraphs:
        npr = p._p.find(qn("w:pPr"))
        if npr is None:
            continue
        num = npr.find(qn("w:numPr"))
        if num is None:
            continue
        nid = num.find(qn("w:numId"))
        if nid is not None and nid.get(qn("w:val")) in ref_numids:
            ref_paras.append(p)
    check(label + " 50 numbered reference paragraphs", len(ref_paras) == 50, str(len(ref_paras)))
    if ref_paras:
        check(label + " first ref text sane", ref_paras[0].text.strip().startswith("中华人民共和国教育部"),
              ref_paras[0].text[:40])
        check(label + " last ref text sane", "CORTEZ" in ref_paras[-1].text.upper(), ref_paras[-1].text[:40])

    # superscript REF field runs
    bad_sup = 0
    for p in doc.paragraphs:
        runs = p.runs
        in_field = False
        for r in runs:
            rpr = r._r.find(qn("w:rPr"))
            sup = False
            if rpr is not None:
                va = rpr.find(qn("w:vertAlign"))
                sup = va is not None and va.get(qn("w:val")) == "superscript"
            xml = etree.tostring(r._r, encoding="unicode")
            has_fld = "fldChar" in xml
            has_instr = "REF ref_" in (r.text or "") or 'REF ref_' in xml
            if has_fld:
                if not sup:
                    bad_sup += 1
                if 'w:fldCharType="begin"' in xml:
                    in_field = True
                elif 'w:fldCharType="end"' in xml:
                    in_field = False
            elif has_instr and "REF ref_" in xml:
                if not sup:
                    bad_sup += 1
            elif in_field and r.text:
                if not sup:
                    bad_sup += 1
    check(label + " REF field runs superscript", bad_sup == 0, str(bad_sup))

    # numbering.xml order and lvlText
    numxml = etree.fromstring(z.read("word/numbering.xml"))
    kids = list(numxml)
    idx_abs = [i for i, k in enumerate(kids) if k.tag == W + "abstractNum"]
    idx_num = [i for i, k in enumerate(kids) if k.tag == W + "num"]
    check(label + " abstractNum before num", bool(idx_abs) and (not idx_num or max(idx_abs) < min(idx_num)),
          "abs=%s num=%s" % (idx_abs[:3], idx_num[:3]))
    lvltexts = [e.get(W + "val") for e in numxml.iter(W + "lvlText")]
    check(label + " [%1] lvlText present", "[%1]" in lvltexts, str(lvltexts[:5]))

    # footer PAGE
    footer_pages = []
    for name in z.namelist():
        if re.match(r"word/footer\d+\.xml$", name):
            fx = etree.fromstring(z.read(name))
            has = any((e.text or "").strip() == "PAGE" for e in fx.iter(W + "instrText"))
            if has:
                footer_pages.append(name)
    check(label + " exactly one footer has PAGE", len(footer_pages) == 1, str(footer_pages))

    # ---- math ----
    M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
    omath = list(docxml.iter(M + "oMath"))
    check(label + " 35 oMath total", len(omath) == 35, str(len(omath)))
    all_mt = "".join((e.text or "") for e in docxml.iter(M + "t"))
    check(label + " no math residue", not re.search(r"[\\¿#$]", all_mt),
          repr([s for s in re.findall(r".{0,5}[\\¿#$].{0,5}", all_mt)][:5]))
    eq_para_nums = []
    eq_tabbed = 0
    for p in doc.paragraphs:
        if not any(True for _ in p._p.iter(M + "oMath")):
            continue
        mt = re.fullmatch(r"（(\d+)）", p.text.strip())
        if mt:
            eq_para_nums.append(int(mt.group(1)))
            npr = p._p.find(qn("w:pPr"))
            tabs = npr.find(qn("w:tabs")) if npr is not None else None
            vals = {}
            if tabs is not None:
                for tb in tabs.findall(qn("w:tab")):
                    vals[tb.get(qn("w:val"))] = tb.get(qn("w:pos"))
            if vals.get("center") == "4139" and vals.get("right") == "8277":
                eq_tabbed += 1
    check(label + " 14 display equations", len(eq_para_nums) == 14, str(len(eq_para_nums)))
    check(label + " eq numbers 1..14 once", sorted(eq_para_nums) == list(range(1, 15)), str(sorted(eq_para_nums)))
    check(label + " display eqs center/right tabbed", eq_tabbed == 14, str(eq_tabbed))
    refs_eq = sorted(set(int(n) for n in re.findall(r"式（(\d+)）", alltxt)))
    check(label + " in-text eq refs valid", all(1 <= n <= 14 for n in refs_eq), str(refs_eq))

    # ---- tables / figures ----
    check(label + " 22 tables", len(doc.tables) == 22, str(len(doc.tables)))
    tab_pat = r"(A2[0-1]|A1[0-9]|A[1-9]|\d+)"
    cn_tab_caps = [t for t in body_texts if re.match(r"^表\s*" + tab_pat + r"　", t)]
    en_tab_caps = [t for t in body_texts if re.match(r"^Table\s*" + tab_pat + r"　", t)]
    cn_fig_caps = [t for t in body_texts if re.match(r"^图\s*(A[1-9]|\d+)　", t)]
    en_fig_caps = [t for t in body_texts if re.match(r"^Figure\s*(A[1-9]|\d+)　", t)]
    check(label + " 22 CN table captions", len(cn_tab_caps) == 22, str(len(cn_tab_caps)))
    check(label + " 22 EN table captions", len(en_tab_caps) == 22, str(len(en_tab_caps)))
    check(label + " 9 CN figure captions", len(cn_fig_caps) == 9, str(len(cn_fig_caps)))
    check(label + " 9 EN figure captions", len(en_fig_caps) == 9, str(len(en_fig_caps)))
    check(label + " 9 inline images", len(doc.inline_shapes) == 9, str(len(doc.inline_shapes)))

    # in-text citations of every float (captions themselves excluded)
    cap_re = re.compile(r"^(表|Table|图|Figure)\s*(A2[0-1]|A1[0-9]|A[1-9]|\d+)　")
    body_only = [t for t in body_texts if not cap_re.match(t)]
    for n in ["1"] + ["A%d" % i for i in range(1, 22)]:
        pat = r"表\s*%s(?![\d])" % n
        check(label + " table %s cited in text" % n,
              any(re.search(pat, t) for t in body_only))
    for n in list(range(1, 3)) + ["A%d" % i for i in range(1, 8)]:
        pat = r"图\s*%s(?![\d])" % n
        check(label + " figure %s cited in text" % n,
              any(re.search(pat, t) for t in body_only))

    # ---- token values present ----
    missing = []
    for k in USED_TOKENS:
        v = T.get(k)
        if v is None:
            missing.append("%s=<undefined>" % k)
        elif v and v not in alltxt:
            missing.append("%s=%s" % (k, v))
    check(label + " all token values present", not missing, "; ".join(missing[:8]))
    check(label + " no unresolved placeholders",
          ("{v8" not in alltxt) and ("{{" not in alltxt) and ("}}" not in alltxt) and ("$" not in alltxt)
          and ("**" not in alltxt) and ("@@" not in alltxt))

    # ---- punctuation ----
    check(label + " curly quotes balanced", alltxt.count("“") == alltxt.count("”"),
          "%d/%d" % (alltxt.count("“"), alltxt.count("”")) + " pairs")
    check(label + " no ASCII double quotes", '"' not in alltxt, str(alltxt.count('"')))
    # CJK half-width punctuation, references excluded
    try:
        ref_start = next(i for i, t in enumerate(body_texts) if t.strip() == "参考文献")
    except StopIteration:
        ref_start = len(body_texts)
    pre = "\n".join(body_texts[:ref_start])
    hits = re.findall(r"[一-鿿][,;:()]|[,;:()][一-鿿]", pre)
    check(label + " no half-width punct beside CJK", not hits, str(hits[:10]))

    # ---- front matter ----
    joined = "\n".join(body_texts[:40])
    check(label + " CNY title present", "从状态表征到可审计决策" in joined)
    check(label + " EN title present", "From State Representation to Auditable Decisions" in joined)
    has_clc = "中图分类号" in joined
    if label == "MAIN":
        check(label + " CLC present", has_clc)
    else:
        check(label + " CLC removed", not has_clc)
    check(label + " keywords present", "关键词" in joined and "Key words" in joined)
    abs_p = next((t for t in body_texts if t.startswith("摘要：")), "")
    n_han = len(re.findall(r"[一-鿿]", abs_p.split("摘要：", 1)[-1]))
    check(label + " abstract 280-300 hanzi", 280 <= n_han <= 300, str(n_han))

print("\n=== two-version consistency ===")
mdoc = Document(MAIN)
pdoc = Document(PLAIN)
main_txt = [t for t in para_texts(mdoc) if t.strip()]
plain_txt = [t for t in para_texts(pdoc) if t.strip()]
trim_prefix = ("中图分类号", "作者贡献", "基金项目", "收稿日期")
main_kept = [t for t in main_txt if not t.startswith(trim_prefix)]
plain_kept = [t for t in plain_txt if not t.startswith(trim_prefix)]
check("paragraph text identical after trim", main_kept == plain_kept,
      "diff at %s" % next((i for i, (a, b) in enumerate(zip(main_kept, plain_kept)) if a != b), "len") )
check("table cell text identical",
      [[c.text for c in row.cells] for t in mdoc.tables for row in t.rows]
      == [[c.text for c in row.cells] for t in pdoc.tables for row in t.rows])
check("no 待补充 in either version", all("待补充" not in t for t in plain_txt + main_txt))
check("main keeps 作者贡献/基金项目 labels blank",
      any(t.strip() == "作者贡献：" for t in main_txt)
      and any(t.strip() == "基金项目：" for t in main_txt))

print("\n=== files ===")
for f in (MAIN, PLAIN, PDF):
    print(os.path.basename(f), os.path.getsize(f))
    with open(f, "rb") as fh:
        print(" sha256", hashlib.sha256(fh.read()).hexdigest())

print("\nSUMMARY: %d passed, %d failed" % (len(ok), len(bad)))
if bad:
    print("FAILED:")
    for b in bad:
        print(" -", b)
    sys.exit(1)
