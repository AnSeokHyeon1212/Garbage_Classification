"""전이학습 보고서: Markdown → Word(pandoc, 서식은 XML로 직접 지정) → PDF(Word).
python 02_transfer_learning/report/build_tl_report.py <이름> <학번>
이름과 학번은 저장소가 공개되어 있어 파일에 적지 않고 인자로만 받는다.
"""
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from lxml import etree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOCX, PDF = HERE / "transfer_learning_report.docx", HERE / "transfer_learning_report.pdf"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
q = lambda t: f"{{{W}}}{t}"
NS = {"w": W}
NAVY = "1F3A5A"
# 스타일: (크기 pt, 굵게, 색, 앞 간격, 뒤 간격, 줄 간격 pt, 정렬, 다음 문단과 함께)
LOOK = {"Heading1": (15, 1, NAVY, 14, 5, 0, "left", 1), "Heading2": (12.5, 1, NAVY, 12, 4, 0, "left", 1),
        "BodyText": (10, 0, "222222", 0, 5, 15.5, "left", 0), "FirstParagraph": (10, 0, "222222", 0, 5, 15.5, "left", 0),
        "Compact": (10, 0, "222222", 0, 2, 15.5, "left", 0), "TableCaption": (9, 0, "555555", 8, 4, 0, "center", 1),
        "ImageCaption": (9, 0, "555555", 2, 10, 0, "center", 0), "CaptionedFigure": (10.5, 0, "222222", 6, 0, 0, "center", 1),
        "Title": (23, 1, NAVY, 230, 30, 0, "center", 0), "Subtitle": (13, 0, "222222", 8, 0, 0, "center", 0),
        "Author": (13, 0, "222222", 8, 0, 0, "center", 0)}


def el(tag, **kw):
    e = etree.Element(q(tag))
    for k, v in kw.items():
        e.set(q(k), str(v))
    return e


def child(parent, tag, first=False):
    c = parent.find(q(tag))
    if c is None:
        c = el(tag)
        parent.insert(0, c) if first else parent.append(c)
    return c


def edit_styles(xml):
    root = etree.fromstring(xml)
    for s in root.findall("w:style", NS):
        sid = s.get(q("styleId"))
        if sid not in LOOK:
            continue
        size, bold, color, before, after, line, align, keep = LOOK[sid]
        for t in ("pPr", "rPr"):
            for old in s.findall(q(t)):
                s.remove(old)
        p, r = el("pPr"), el("rPr")
        if keep:
            p.append(el("keepNext"))
        sp = el("spacing", before=int(before * 20), after=int(after * 20), line=int(line * 20) or 240,
                lineRule="atLeast" if line else "auto")
        p.append(sp)
        p.append(el("jc", val=align))
        if sid.startswith("Heading"):
            p.append(el("outlineLvl", val=int(sid[-1]) - 1))
        f = "Malgun Gothic"
        r.append(el("rFonts", ascii=f, hAnsi=f, eastAsia=f, cs=f))
        if bold:
            r.append(el("b"))
        r.append(el("i", val=0))
        r.append(el("color", val=color))
        r.append(el("sz", val=int(size * 2)))
        r.append(el("szCs", val=int(size * 2)))
        s.append(p)
        s.append(r)
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def edit_document(xml):
    root = etree.fromstring(xml)
    body = root.find(q("body"))
    h1 = next(p for p in body.iter(q("p")) if p.find("w:pPr/w:pStyle[@w:val='Heading1']", NS) is not None)
    h1.find(q("pPr")).insert(1, el("pageBreakBefore"))
    for tbl in body.iter(q("tbl")):
        pr = tbl.find(q("tblPr"))
        # 선은 가로선만. tblPr 자식 순서: … jc, tblBorders, tblLayout, tblCellMar, tblLook
        for old in pr.findall(q("tblBorders")):
            pr.remove(old)
        tw = child(pr, "tblW")
        tw.set(q("type"), "pct"), tw.set(q("w"), "5000")
        b = el("tblBorders")
        for side in ("top", "bottom", "insideH"):
            b.append(el(side, val="single", sz=4, space=0, color="BFBFBF"))
        pr.insert(list(pr).index(pr.find(q("tblLayout"))), b) if pr.find(q("tblLayout")) is not None else pr.insert(2, b)
        rows = tbl.findall(q("tr"))
        for i, tr in enumerate(rows):
            child(tr, "trPr", first=True).insert(0, el("cantSplit"))
            for tc in tr.findall(q("tc")):
                tcpr = child(tc, "tcPr", first=True)
                if i == 0:
                    tcpr.append(el("shd", val="clear", color="auto", fill="E6EEF5"))
                tcpr.append(el("vAlign", val="center"))
                for p in tc.findall(q("p")):
                    ppr = child(p, "pPr", first=True)
                    at = 1 if ppr.find(q("pStyle")) is not None else 0
                    if i < len(rows) - 1:              # 표가 두 쪽으로 갈라지지 않게
                        ppr.insert(at, el("keepNext"))
                        at += 1
                    ppr.insert(at, el("spacing", before=40, after=40, line=240, lineRule="auto"))
                    for r in p.iter(q("r")):
                        rpr = child(r, "rPr", first=True)
                        if i == 0 and rpr.find(q("b")) is None:
                            rpr.append(el("b"))
                        rpr.append(el("sz", val=18))
                        rpr.append(el("szCs", val=18))
        # 표 바로 뒤 문단이 붙지 않게
        nxt = tbl.getnext()
        while nxt is not None and nxt.tag != q("p"):
            nxt = nxt.getnext()
        if nxt is not None:
            ppr = child(nxt, "pPr", first=True)
            if ppr.find("w:pStyle[@w:val='Heading1']", NS) is None and ppr.find("w:pStyle[@w:val='Heading2']", NS) is None \
                    and ppr.find(q("spacing")) is None:
                ppr.insert(1, el("spacing", before=140, after=100, line=310, lineRule="atLeast"))
    sect = body.find(q("sectPr"))
    for c in list(sect):
        sect.remove(c)
    rid = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    foot = el("footerReference", type="default")
    foot.set(rid, "rIdFooterTL")
    for e in (foot, el("pgSz", w=11906, h=16838),
              el("pgMar", top=1050, bottom=1050, left=1150, right=1150, header=600, footer=600, gutter=0), el("titlePg")):
        sect.append(e)
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


FOOTER = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:ftr xmlns:w="{W}"><w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
          '<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
          '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>')


def style_docx(path):
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(path) as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
        for n in zi.namelist():
            d = zi.read(n)
            if n == "word/styles.xml":
                d = edit_styles(d)
            elif n == "word/document.xml":
                d = edit_document(d)
            elif n == "word/_rels/document.xml.rels":
                d = d.replace(b"</Relationships>", b'<Relationship Id="rIdFooterTL" Type="http://schemas.openxmlformats.org/'
                              b'officeDocument/2006/relationships/footer" Target="footer_tl.xml"/></Relationships>')
            elif n == "[Content_Types].xml":
                d = d.replace(b"</Types>", b'<Override PartName="/word/footer_tl.xml" ContentType="application/vnd.'
                              b'openxmlformats-officedocument.wordprocessingml.footer+xml"/></Types>')
            zo.writestr(n, d)
        zo.writestr("word/footer_tl.xml", FOOTER)
    shutil.move(tmp, path)


def to_pdf():
    # 한글 경로가 섞인 명령을 피하려고 임시 폴더에서 변환한다
    import tempfile
    d = Path(tempfile.mkdtemp())
    shutil.copy(DOCX, d / "a.docx")
    ps = (f"$w=New-Object -ComObject Word.Application; $w.DisplayAlerts=0; try {{ $d=$w.Documents.Open('{d}\\a.docx',$false,$true);"
          f"$d.ExportAsFixedFormat('{d}\\a.pdf',17); $d.Close([ref]0) }} finally {{ $w.Quit([ref]0) }}")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, timeout=150)
    shutil.copy(d / "a.pdf", PDF)


# 그림 폭 (Word). md는 GitHub에서도 읽도록 pandoc 문법 없이 쓰고 빌드할 때 붙인다. None = Word에서는 뺀다(10쪽 제한)
WIDTH = {"tl_error_rate.png": "12cm", "source_examples.png": None, "preprocess_steps.png": "9cm",
         "tl_curve_efficientnet_b3_224.png": "12cm", "tl_confusion_test.png": "9.5cm",
         "tl_confusion_test_ext.png": "8cm", "tl_tuned_vs_base.png": "14cm"}


def to_pandoc(text):
    """GitHub용 md → pandoc용: 첫 장 앞(제목·안내) 제거, *표 N. …* → 표 캡션, 그림 폭 추가"""
    text = text[text.index("# 1. "):]
    text = re.sub(r"^\*(표 \d+\..*)\*$", r": \1", text, flags=re.M)
    def width(m):
        w = WIDTH[Path(m.group(2)).name]
        return f"![{m.group(1)}]({m.group(2)}){{width={w}}}" if w else ""
    text = re.sub(r"!\[(.*?)\]\((.*?)\)", width, text)
    n = 0
    def renum(m):                     # 뺀 그림이 있으면 그림 번호를 다시 매긴다
        nonlocal n
        n += 1
        return f"그림 {n}."
    text = re.sub(r"그림 \d+\.", renum, text)
    assert "{{" not in text and not re.search(r"^\*표", text, flags=re.M), "변환이 덜 됨"
    return text


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    name, sid = sys.argv[1:3]
    src = HERE.parent / "README.md"
    md = HERE / "_build.md"     # 임시 파일 (빌드 후 삭제)
    md.write_text(to_pandoc(src.read_text(encoding="utf-8")), encoding="utf-8")
    subprocess.run(["pandoc", str(md), "-o", str(DOCX), "--resource-path", str(HERE.parent), "--reference-doc",
                    str(ROOT / "docs/report/reference.docx"), "-M", "lang=ko-KR", "-M", "title=쓰레기 이미지 분류: 전이학습 전후 비교",
                    "-M", f"subtitle=학번 {sid}", "-M", f"author=이름 {name}", "--fail-if-warnings"], check=True, cwd=HERE.parent)
    md.unlink()
    style_docx(DOCX)
    to_pdf()
    print("saved", DOCX.name, PDF.name)
