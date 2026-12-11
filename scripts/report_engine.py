"""Builds a .docx from the CU practice-report template (example.docx): keeps its styles, numbering, page setup, title page
and page-number footer, and replaces the body with generated blocks. Used by make_report.py.

Inline markup in text: **bold**, *italic*, _{subscript}, ^{superscript}, {{fn:key1,key2}} – a footnote (подстрочная
библиографическая ссылка) on the sources key1, key2; the space before the mark is removed.
"""
import re, zipfile, shutil, struct
from pathlib import Path
from xml.sax.saxutils import escape

TEXT_W = 9640          # text width in twips (A4 11910 - margins 1559 - 708 - 3)
EMU_CM = 360000
FN_STYLE, FN_REF_STYLE = "175", "177"      # template styles «footnote text» and «footnote reference»


class Footnotes:
    """Footnotes in document order. The first footnote on a source is the full reference, a footnote right after one on the same
    single source is «Ibid.», any other repeat is the short form (ГОСТ Р 7.0.5-2008, пп. 8.4, 8.10). Several sources in one
    footnote are separated by « ; » (п. 9.1). `seen` keeps the order of first mention for the list of sources."""
    def __init__(self):
        self.items, self.seen, self.prev = [], [], None
        self.first = self.repeat = None; self.brackets = False

    def setup(self, first, repeat, ibid="Ibid.", brackets=False):
        """brackets=True: no footnotes, the citation becomes the number of the source in the list in square brackets
        (ГОСТ 7.32-2017, пп. 5.10.2 и 6.9.1); several sources are separated by «; » (ГОСТ Р 7.0.5-2008, п. 7.5.4)."""
        self.__init__(); self.first, self.repeat, self.ibid, self.brackets = first, repeat, ibid, brackets

    def bracket(self, keys):
        for k in keys:
            if k not in self.seen:
                self.seen.append(k)
        return "[" + "; ".join(str(n) for n in sorted(self.seen.index(k) + 1 for k in keys)) + "]"

    def add(self, keys):
        parts = []
        for k in keys:
            if k in self.seen:
                parts.append(self.ibid if (len(keys) == 1 and self.prev == k) else self.repeat(k))
            else:
                parts.append(self.first(k)); self.seen.append(k)
        text = " ; ".join([p[:-1] if p.endswith(").") else p for p in parts[:-1]] + parts[-1:])
        self.prev = keys[0] if len(keys) == 1 else None
        self.items.append(text)
        return len(self.items)

    def xml(self):
        rpr = '<w:rPr><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr>'
        return "".join(
            f'<w:footnote w:id="{i}"><w:p><w:pPr><w:pStyle w:val="{FN_STYLE}"/><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/>'
            f'<w:ind w:start="141" w:firstLine="708"/><w:jc w:val="start"/></w:pPr>'
            f'<w:r><w:rPr><w:rStyle w:val="{FN_REF_STYLE}"/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr><w:footnoteRef/></w:r>'
            f'<w:r>{rpr}<w:t xml:space="preserve"> {escape(t)}</w:t></w:r></w:p></w:footnote>'
            for i, t in enumerate(self.items, 1))


FN = Footnotes()


def runs(text, size=None, bold=False, italic=False):
    """text with **bold**, *italic*, _{sub}, ^{sup}, {{fn:keys}} -> w:r elements"""
    out = []
    if FN.brackets:
        text = re.sub(r"\s*\{\{fn:([^}]*)\}\}", lambda m: "\u00a0" + FN.bracket([k.strip() for k in m.group(1).split(",")]), text)
    text = re.sub(r"\s+(?=\{\{fn:)", "", text)
    tokens = re.split(r"(\{\{fn:[^}]*\}\}|\*\*.+?\*\*|\*[^*]+?\*|_\{[^}]*\}|\^\{[^}]*\})", text)
    for t in tokens:
        if not t:
            continue
        if t.startswith("{{fn:"):
            n = FN.add([k.strip() for k in t[5:-2].split(",")])
            sz = f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>' if size else ""
            out.append(f'<w:r><w:rPr><w:rStyle w:val="{FN_REF_STYLE}"/>{sz}</w:rPr><w:footnoteReference w:id="{n}"/></w:r>')
            continue
        b, i, va = bold, italic, None
        if t.startswith("**") and t.endswith("**"):
            t, b = t[2:-2], True
        elif t.startswith("*") and t.endswith("*") and len(t) > 1:
            t, i = t[1:-1], True
        elif t.startswith("_{"):
            t, va = t[2:-1], "subscript"
        elif t.startswith("^{"):
            t, va = t[2:-1], "superscript"
        rpr = ""
        if b: rpr += '<w:b w:val="1"/><w:bCs w:val="1"/>'
        if i: rpr += '<w:i w:val="1"/><w:iCs w:val="1"/>'
        if size: rpr += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
        if va: rpr += f'<w:vertAlign w:val="{va}"/>'
        parts = t.split("\t")
        for k, part in enumerate(parts):
            if k:
                out.append(f'<w:r>{"<w:rPr>" + rpr + "</w:rPr>" if rpr else ""}<w:tab/></w:r>')
            if part:
                out.append(f'<w:r>{"<w:rPr>" + rpr + "</w:rPr>" if rpr else ""}<w:t xml:space="preserve">{escape(part)}</w:t></w:r>')
    return "".join(out)


class Doc:
    def __init__(self):
        self.body = []; self.images = []; self.n_fig = 0; self.n_tab = 0; self.n_eq = 0; self.toc = []
        self.sec = None    # current top-level section number for figure/table numbering
        self._id = 100

    # paragraphs
    def p(self, text, indent=True, jc="both", keep=False, size=None, before=0, after=0):
        ind = '<w:ind w:start="141" w:firstLine="708"/>' if indent else '<w:ind w:start="141"/>'
        kn = '<w:keepNext w:val="1"/>' if keep else ""
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="700"/>{kn}<w:spacing w:before="{before}" w:after="{after}" w:line="360" w:lineRule="auto"/>{ind}<w:jc w:val="{jc}"/></w:pPr>{runs(text, size)}</w:p>')

    def empty(self):
        self.body.append('<w:p><w:pPr><w:pStyle w:val="700"/><w:spacing w:line="360" w:lineRule="auto"/></w:pPr></w:p>')

    def bullets(self, items, numbered=False):
        for k, t in enumerate(items, 1):
            mark = f"{k}) " if numbered else "– "
            self.body.append('<w:p><w:pPr><w:pStyle w:val="700"/><w:spacing w:before="0" w:after="0" w:line="360" w:lineRule="auto"/>'
                             f'<w:ind w:start="1134" w:hanging="284"/><w:jc w:val="both"/></w:pPr>{runs(mark + t)}</w:p>')

    def h1(self, text, center=True, toc=True, newpage=True):
        """top-level heading in the template's Heading 1 style, on a new page, followed by an empty line as in the template"""
        if toc: self.toc.append((1, text))
        jc = '<w:jc w:val="center"/>' if center else '<w:ind w:start="141" w:end="0"/><w:jc w:val="start"/>'
        pb = '<w:pageBreakBefore w:val="1"/>' if newpage else ""
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="694"/><w:keepNext w:val="1"/>{pb}<w:spacing w:line="360" w:lineRule="auto"/>{jc}</w:pPr>{runs(text)}</w:p>')
        self.body.append('<w:p><w:pPr><w:pStyle w:val="700"/><w:keepNext w:val="1"/><w:spacing w:line="360" w:lineRule="auto"/></w:pPr></w:p>')

    def h2(self, text, toc=True):
        if toc: self.toc.append((2, text))
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="695"/><w:keepNext w:val="1"/><w:spacing w:before="240" w:after="120" w:line="360" w:lineRule="auto"/>'
                         f'<w:ind w:start="141" w:firstLine="708"/><w:jc w:val="both"/></w:pPr>{runs(text)}</w:p>')

    def formula(self, text):
        self.n_eq += 1
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="700"/><w:tabs><w:tab w:val="center" w:pos="{TEXT_W // 2}"/><w:tab w:val="right" w:pos="{TEXT_W}"/></w:tabs>'
                         f'<w:spacing w:before="120" w:after="120" w:line="360" w:lineRule="auto"/></w:pPr>{runs(chr(9) + text + chr(9) + f"({self.n_eq})")}</w:p>')
        return self.n_eq

    # tables
    def table(self, caption, header, rows, widths, num_cols=(), size=22, bold_rows=()):
        """caption above the table, as 'Таблица N – caption'; widths are fractions of the text width"""
        self.n_tab += 1; n = self.n_tab
        self.p(f"Таблица {n} – {caption}", indent=False, jc="start", keep=True, before=120)
        tw = [int(TEXT_W * w / sum(widths)) for w in widths]
        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in tw)
        def cell(t, w, j, head=False, bold=False):
            jc = "end" if (j in num_cols and not head) else ("center" if head else "start")
            return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/></w:tcPr><w:p><w:pPr><w:pStyle w:val="702"/><w:keepNext w:val="1"/>'
                    f'<w:spacing w:before="20" w:after="20" w:line="240" w:lineRule="auto"/><w:jc w:val="{jc}"/></w:pPr>{runs(str(t), size, bold=head or bold)}</w:p></w:tc>')
        trs = ['<w:tr><w:trPr><w:tblHeader w:val="1"/><w:cantSplit w:val="1"/></w:trPr>' + "".join(cell(h, tw[j], j, head=True) for j, h in enumerate(header)) + "</w:tr>"]
        for i, r in enumerate(rows):
            trs.append('<w:tr><w:trPr><w:cantSplit w:val="1"/></w:trPr>' + "".join(cell(c, tw[j], j, bold=i in bold_rows) for j, c in enumerate(r)) + "</w:tr>")
        self.body.append(f'<w:tbl><w:tblPr><w:tblStyle w:val="48"/><w:tblW w:w="{sum(tw)}" w:type="dxa"/><w:tblInd w:w="141" w:type="dxa"/>'
                         f'<w:tblLayout w:type="fixed"/><w:tblLook w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1" w:val="04a0"/></w:tblPr>'
                         f'<w:tblGrid>{grid}</w:tblGrid>{"".join(trs)}</w:tbl>')
        self.body.append('<w:p><w:pPr><w:pStyle w:val="700"/><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr></w:p>')
        return n

    # figures
    def figure(self, path, caption, width_cm=16.0):
        self.n_fig += 1; n = self.n_fig
        w, h = png_size(path); cx = int(width_cm * EMU_CM); cy = int(cx * h / w)
        rid = f"rIdImg{n}"; self.images.append((rid, Path(path), f"report_fig{n}.png")); self._id += 1
        drawing = (f'<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
                   f'<wp:docPr id="{self._id}" name="Рисунок {n}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
                   f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:nvPicPr><pic:cNvPr id="{self._id}" name="report_fig{n}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
                   f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
                   f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing>')
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="700"/><w:keepNext w:val="1"/><w:spacing w:before="120" w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr><w:r>{drawing}</w:r></w:p>')
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="700"/><w:spacing w:before="60" w:after="120" w:line="360" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr>{runs(f"Рисунок {n} – {caption}")}</w:p>')
        return n

    # references and TOC
    def refs(self, items):
        """list of sources, ГОСТ 7.32-2017, п. 6.16: numbered «1.», from the paragraph indent (the template's list 1 is patched
        in build() to «%1.» followed by a space); left-aligned, so that long URLs do not stretch the lines"""
        self.numbered_refs = True
        for t in items:
            self.body.append('<w:p><w:pPr><w:pStyle w:val="701"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>'
                             '<w:spacing w:line="360" w:lineRule="auto"/>'
                             f'<w:ind w:start="141" w:end="0" w:firstLine="708"/><w:jc w:val="start"/><w:rPr><w:sz w:val="24"/></w:rPr></w:pPr>{runs(t, 24)}</w:p>')

    def toc_field(self, entries):
        """TOC field; the visible result lists the headings, Word fills the page numbers on update (asked on open)"""
        out = []
        for k, (lvl, text) in enumerate(entries):
            ind = 141 if lvl == 1 else 567
            begin = ('<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> TOC \\o "1-2" \\h \\z \\u </w:instrText></w:r>'
                     '<w:r><w:fldChar w:fldCharType="separate"/></w:r>') if k == 0 else ""
            end = '<w:r><w:fldChar w:fldCharType="end"/></w:r>' if k == len(entries) - 1 else ""
            out.append(f'<w:p><w:pPr><w:pStyle w:val="{181 if lvl == 1 else 182}"/><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="{TEXT_W}"/></w:tabs>'
                       f'<w:spacing w:after="0" w:line="360" w:lineRule="auto"/><w:ind w:start="{ind}"/></w:pPr>{begin}{runs(text, 24)}{end}</w:p>')
        return "".join(out)

    def page_break(self):
        self.body.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')


def png_size(p):
    with open(p, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


def build(doc, template, out, title_page_fn, toc_marker="@@TOC@@", core_title=""):
    """unpack the template, keep the title page, replace the body, add images, drop comments, write `out`"""
    tmp = Path(out).with_suffix(".build"); shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(template) as z:
        z.extractall(tmp)
    W = tmp / "word"
    x = (W / "document.xml").read_text(encoding="utf-8")
    x = re.sub(r' vyd:_id="[^"]+"', "", x)
    b = x.index("<w:body>") + len("<w:body>")
    s0 = re.search(r"<w:sectPr\b.*?</w:sectPr>", x, re.S)
    end_title = x.index("</w:p>", s0.end()) + len("</w:p>")
    secs = list(re.finditer(r"<w:sectPr\b.*?</w:sectPr>", x, re.S))
    final_sect = next(m.group(0) for m in secs if "footerReference" in m.group(0))
    title = title_page_fn(x[b:end_title])
    body = "".join(doc.body).replace(f"<w:p>{toc_marker}</w:p>", doc.toc_field(doc.toc))
    x = x[:b] + title + body + final_sect + "</w:body></w:document>"
    if "xmlns:pic=" not in x[:2000]:
        x = x.replace("<w:document ", '<w:document xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture" ', 1)
    (W / "document.xml").write_text(x, encoding="utf-8")
    rels = (W / "_rels" / "document.xml.rels").read_text(encoding="utf-8")
    (W / "media").mkdir(exist_ok=True)
    add = ""
    for rid, src, name in doc.images:
        shutil.copy(src, W / "media" / name)
        add += f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{name}"/>'
    # comments of the template are instructions to the author: drop them
    for part in ("comments.xml", "commentsExtended.xml", "commentsIds.xml", "people.xml"):
        rels = re.sub(rf'<Relationship [^>]*Target="{part}"/>', "", rels)
        (W / part).unlink(missing_ok=True)
        for rp in (W / "_rels").glob(part + ".rels"):
            rp.unlink()
    rels = rels.replace("</Relationships>", add + "</Relationships>")
    (W / "_rels" / "document.xml.rels").write_text(rels, encoding="utf-8")
    # list of sources: number «1.» + space from the paragraph indent (ГОСТ 7.32-2017, п. 6.16) instead of the template's «1» + tab
    if getattr(doc, "numbered_refs", False):
        nx = (W / "numbering.xml").read_text(encoding="utf-8")
        aid = re.search(r'<w:num w:numId="1"[^>]*>\s*<w:abstractNumId w:val="(\d+)"/>', nx).group(1)
        m = re.search(rf'<w:abstractNum [^>]*w:abstractNumId="{aid}".*?</w:abstractNum>', nx, re.S)
        lvl0 = re.search(r'<w:lvl w:ilvl="0".*?</w:lvl>', m.group(0), re.S).group(0)
        new0 = (lvl0.replace('<w:suff w:val="tab"/>', '<w:suff w:val="space"/>').replace('<w:lvlText w:val="%1"/>', '<w:lvlText w:val="%1."/>')
                .replace('<w:ind w:start="500" w:hanging="359"/>', '<w:ind w:start="141" w:firstLine="708"/>'))
        nx = nx[:m.start()] + m.group(0).replace(lvl0, new0) + nx[m.end():]
        (W / "numbering.xml").write_text(nx, encoding="utf-8")
    # footnotes: the template already has footnotes.xml with the separators (ids -1, 0), its relationship and content type.
    # ГОСТ 7.32-2017, п. 6.7.4 and 6.1.1: footnote from the paragraph indent, separated by a short line (Word's separator), 12 pt.
    fx = (W / "footnotes.xml").read_text(encoding="utf-8")
    fx = re.sub(r'<w:footnote w:id="[1-9]\d*".*?</w:footnote>', "", fx, flags=re.S)       # the template's own footnotes
    (W / "footnotes.xml").write_text(fx.replace("</w:footnotes>", FN.xml() + "</w:footnotes>"), encoding="utf-8")
    if FN.items:
        sx = (W / "styles.xml").read_text(encoding="utf-8")
        for sid in (FN_STYLE, "176"):
            sx = re.sub(rf'(<w:style [^>]*w:styleId="{sid}".*?)<w:sz w:val="18"/>(.*?</w:style>)', r'\1<w:sz w:val="24"/><w:szCs w:val="24"/>\2', sx, count=1, flags=re.S)
        (W / "styles.xml").write_text(sx, encoding="utf-8")
    ct = (tmp / "[Content_Types].xml").read_text(encoding="utf-8")
    for part in ("comments.xml", "commentsExtended.xml", "commentsIds.xml", "people.xml"):
        ct = re.sub(rf'<Override PartName="/word/{part}"[^>]*/>', "", ct)
    (tmp / "[Content_Types].xml").write_text(ct, encoding="utf-8")
    # ask Word to update the table of contents on opening
    st = (W / "settings.xml").read_text(encoding="utf-8")
    if "updateFields" not in st:
        for anchor in ("<w:hdrShapeDefaults", "<w:footnotePr", "<w:endnotePr", "<w:compat", "<w:docVars", "<w:rsids", "<m:mathPr", "<w:themeFontLang", "<w:clrSchemeMapping", "<w:shapeDefaults", "<w:decimalSymbol", "<w:listSeparator", "</w:settings>"):
            if anchor in st:
                st = st.replace(anchor, '<w:updateFields w:val="true"/>' + anchor, 1); break
    (W / "settings.xml").write_text(st, encoding="utf-8")
    core = tmp / "docProps" / "core.xml"     # fresh properties: title only, no names of the template's editors
    import datetime
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    core.write_text('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                    '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" '
                    'xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
                    f'<dc:title>{escape(core_title)}</dc:title><cp:revision>1</cp:revision>'
                    f'<dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created><dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>'
                    '</cp:coreProperties>', encoding="utf-8")
    Path(out).unlink(missing_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        files = sorted(p for p in tmp.rglob("*") if p.is_file())
        ct_first = [p for p in files if p.name == "[Content_Types].xml"] + [p for p in files if p.name != "[Content_Types].xml"]
        for p in ct_first:
            z.write(p, p.relative_to(tmp).as_posix())
    shutil.rmtree(tmp)
