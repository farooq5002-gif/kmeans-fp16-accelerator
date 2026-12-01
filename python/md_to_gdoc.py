"""
md_to_gdoc.py – Convert REPORT.md and VIVA_QA.md into Google-Docs-ready .docx and .html.

Pure Python 3 standard library only (no python-docx or third-party libraries).
Replaces LaTeX math ($...$) with clean Unicode and Mermaid source blocks with
clean ASCII diagrams so everything renders cleanly when uploaded to Google Docs
or copied into a Google Doc from a browser.
"""

import os
import re
import zipfile
from xml.sax.saxutils import escape as xml_escape
from html import escape as html_escape


# ── Pre-clean markdown for Google Docs (no raw LaTeX or raw Mermaid) ──

MERMAID_REPLACEMENTS = {
    0: """+------------------------------------------------------------------------+
|                              kmeans_top                                |
|                                                                        |
|  +------------------------------------------------------------------+  |
|  | Control FSM:  LOAD (0) -> ASSIGN (1) -> UPDATE (2) -> CHECK (3)  |  |
|  |                                                    -> DONE (4)   |  |
|  +------------------------------------------------------------------+  |
|                                                                        |
|  [init_centroid_mem] --(on LOAD/rst)--> [centroid_mem (3 x 2 x FP16)]  |
|  [point_mem (32 x 2 x FP16)] ------------+             |               |
|                                          v             v               |
|                                   +-------------------------+          |
|                                   |     dist_parallel       |          |
|                                   | (K=3 parallel dist_unit)|          |
|                                   +-------------------------+          |
|                                                | d0, d1, d2            |
|                                                v                       |
|                                   +-------------------------+          |
|                                   |       argmin_unit       |          |
|                                   | (K-1 fp16_cmp chain)    |          |
|                                   +-------------------------+          |
|                                        |               |               |
|                                        v               v               |
|                             [label_mem (32x2b)]  [accum_update]        |
|                                                  (Q39.24 + recip_lut)  |
|                                                        | new centroids |
|                                                        +--> centroid_mem
+------------------------------------------------------------------------+""",
    1: """  p.x --->| fp16_addsub |--- dx --->| fp16_mul |--- dx^2 ---+
  c.x --->|  (sub, m=1) |           | (square) |            |--->| fp16_addsub |---> d^2
                                                            |    |  (add, m=0) |
  p.y --->| fp16_addsub |--- dy --->| fp16_mul |--- dy^2 ---+
  c.y --->|  (sub, m=1) |           | (square) |""",
    2: """  [START] ---> (0: LOAD) ---[start == 1]---> (1: ASSIGN) <--+
                                               |    |       |
                   [point_index < NUM_PTS-1] --+    |       | [iter_count < ITER-1]
                                                    v       |
                  (4: DONE) <--[iter == ITER-1]-- (3: CHECK) <-- (2: UPDATE)""",
}


def clean_math_and_diagrams(md_text):
    """Replace Mermaid blocks with ASCII diagrams and LaTeX math with clean Unicode."""
    mermaid_idx = 0

    def repl_mermaid(match):
        nonlocal mermaid_idx
        art = MERMAID_REPLACEMENTS.get(mermaid_idx, match.group(1))
        mermaid_idx += 1
        return "```text\n" + art + "\n```"

    text = re.sub(r"```mermaid\s*\n(.*?)```", repl_mermaid, md_text, flags=re.DOTALL)

    # Display math blocks
    text = text.replace(
        r"$$\text{Value} = (-1)^{\text{sign}} \times \left(1 + \frac{\text{man}}{1024}\right) \times 2^{\text{exp}-15}$$",
        "Value = (-1)^sign × (1 + man / 1024) × 2^(exp - 15)",
    )

    # Inline math replacements
    replacements = [
        (r"$d^2 = (x - c_x)^2 + (y - c_y)^2$", "d² = (x − cₓ)² + (y − cᵧ)²"),
        (r"$d^2$", "d²"),
        (r"$\sqrt{\cdot}$", "sqrt(·)"),
        (r"$\arg\min_k \sqrt{d_k^2} = \arg\min_k d_k^2$", "argmin_k sqrt(d_k²) = argmin_k d_k²"),
        (r"$(-1)^{\text{sign}} \times (1 + \text{mantissa}/1024) \times 2^{\text{exp}-15}$",
         "(-1)^sign × (1 + mantissa / 1024) × 2^(exp - 15)"),
        (r"$\text{value} = (1 + \text{man}/2^{10}) \times 2^{\text{exp}-15} = \{1, \text{man}\} \times 2^{\text{exp}-25}$",
         "value = (1 + man / 2¹⁰) × 2^(exp − 15) = {1, man} × 2^(exp − 25)"),
        (r"$5 \times 34 = \mathbf{170\text{ clock cycles}}$", "5 × 34 = 170 clock cycles"),
        (r"$34 \times 5 = 170$", "34 × 5 = 170"),
        (r"$32 \times 65504 \approx 2.1 \times 10^6 < 2^{38}$", "32 × 65504 ≈ 2.1 × 10⁶ < 2³⁸"),
        (r"$32 \times 65504$", "32 × 65504"),
        (r"$11\times11$", "11 × 11"),
        (r"$24\times24$", "24 × 24"),
        (r"$\sim 6.1\times 10^{-5}$", "~6.1 × 10⁻⁵"),
        (r"$\sim 255$", "~255"),
        (r"$\pm 65504.0$", "±65504.0"),
        (r"$\pm 65504$", "±65504"),
        (r"$\in [1, 30]$", "in [1, 30]"),
        (r"$\le 1$", "≤ 1"),
        (r"$\le 1\%$", "≤ 1%"),
        (r"$\rightarrow$", "→"),
        (r"$2^{-14}$", "2⁻¹⁴"),
        (r"$2^{24}$", "2²⁴"),
        (r"$65504.0$", "65504.0"),
        (r"$>65504$", "> 65504"),
        (r"$[2, 4)$", "[2, 4)"),
        (r"$[1, 2)$", "[1, 2)"),
        (r"$F_{\max}$", "F_max"),
        (r"`~6.1e-5`", "`6.1e-5`"),
    ]
    for old, new in replacements:
        text = text.replace(old, new)

    # Strip any remaining LaTeX inline $...$ around numbers/expressions
    # while keeping Verilog system tasks ($readmemh, $clog2) untouched.
    text = re.sub(r"\$([0-9(\[\-][^$\n]*?)\$", r"\1", text)

    return text


# ── Simple Markdown Block Parser ──────────────────────────────────────

def parse_markdown_blocks(md_text):
    """Parse markdown into structured blocks: h1, h2, h3, hr, code, table, ul, ol, p."""
    lines = md_text.splitlines()
    blocks = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if stripped == "---":
            blocks.append(("hr", None))
            i += 1
            continue

        # Code block
        if stripped.startswith("```"):
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            blocks.append(("code", "\n".join(code_lines)))
            continue

        # Headings
        if stripped.startswith("### "):
            blocks.append(("h3", stripped[4:].strip()))
            i += 1
            continue
        if stripped.startswith("## "):
            blocks.append(("h2", stripped[3:].strip()))
            i += 1
            continue
        if stripped.startswith("# "):
            blocks.append(("h1", stripped[2:].strip()))
            i += 1
            continue

        # Table
        if stripped.startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|") and "---" in lines[i + 1]:
            rows = []
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            rows.append(headers)
            i += 2  # skip separator row
            while i < n and lines[i].strip().startswith("|"):
                row = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append(row)
                i += 1
            blocks.append(("table", rows))
            continue

        # Bullet list
        if re.match(r"^[-*]\s+", stripped):
            items = []
            while i < n and re.match(r"^\s*[-*]\s+", lines[i]):
                item_text = re.sub(r"^\s*[-*]\s+", "", lines[i]).strip()
                items.append(item_text)
                i += 1
            blocks.append(("ul", items))
            continue

        # Numbered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                item_text = re.sub(r"^\s*\d+\.\s+", "", lines[i]).strip()
                items.append(item_text)
                i += 1
            blocks.append(("ol", items))
            continue

        # Paragraph (collect consecutive non-blank lines that aren't special)
        para_lines = []
        while i < n:
            cur = lines[i].strip()
            if (not cur or cur == "---" or cur.startswith("```") or
                cur.startswith("#") or cur.startswith("|") or
                re.match(r"^[-*]\s+", cur) or re.match(r"^\d+\.\s+", cur)):
                break
            para_lines.append(cur)
            i += 1
        blocks.append(("p", " ".join(para_lines)))

    return blocks


def parse_inline_runs(text):
    """Split inline markdown (**bold**, *italic*, `code`) into (style, text) tuples."""
    pattern = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)")
    runs = []
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            runs.append(("normal", text[pos:m.start()]))
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            runs.append(("bold", tok[2:-2]))
        elif tok.startswith("`") and tok.endswith("`"):
            runs.append(("code", tok[1:-1]))
        elif tok.startswith("*") and tok.endswith("*"):
            runs.append(("italic", tok[1:-1]))
        pos = m.end()
    if pos < len(text):
        runs.append(("normal", text[pos:]))
    return runs


# ── DOCX Writer (pure stdlib OOXML) ────────────────────────────────────

CONTENT_TYPES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
</Types>"""

RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

DOC_RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>"""

STYLES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
    <w:rPr>
      <w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:cs="Arial"/>
      <w:sz w:val="22"/><w:szCs w:val="22"/>
      <w:color w:val="1F2937"/>
    </w:rPr>
    <w:pPr><w:spacing w:after="120" w:line="276" w:lineRule="auto"/></w:pPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="240" w:after="140"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="36"/><w:szCs w:val="36"/><w:color w:val="111827"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="220" w:after="100"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="28"/><w:szCs w:val="28"/><w:color w:val="1D4ED8"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading3">
    <w:name w:val="heading 3"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="160" w:after="80"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="24"/><w:szCs w:val="24"/><w:color w:val="1E3A8A"/></w:rPr>
  </w:style>
</w:styles>"""


def docx_runs_xml(text, force_bold=False):
    out = []
    for style, chunk in parse_inline_runs(text):
        escaped = xml_escape(chunk)
        rpr = []
        if force_bold or style == "bold":
            rpr.append("<w:b/>")
        if style == "italic":
            rpr.append("<w:i/>")
        if style == "code":
            rpr.append('<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/>')
            rpr.append('<w:sz w:val="20"/><w:szCs w:val="20"/>')
            rpr.append('<w:shd w:val="clear" w:color="auto" w:fill="F3F4F6"/>')
        rpr_xml = f"<w:rPr>{''.join(rpr)}</w:rPr>" if rpr else ""
        out.append(f'<w:r>{rpr_xml}<w:t xml:space="preserve">{escaped}</w:t></w:r>')
    return "".join(out)


def docx_para(text, style=None, prefix="", indent_twips=0):
    ppr = []
    if style:
        ppr.append(f'<w:pStyle w:val="{style}"/>')
    if indent_twips > 0:
        ppr.append(f'<w:ind w:left="{indent_twips}" w:hanging="240"/>')
    ppr_xml = f"<w:pPr>{''.join(ppr)}</w:pPr>" if ppr else ""
    return f"<w:p>{ppr_xml}{docx_runs_xml(prefix + text)}</w:p>"


def docx_code_block(code_text):
    lines = code_text.splitlines()
    paras = []
    for ln in lines:
        escaped = xml_escape(ln if ln else " ")
        paras.append(
            '<w:p>'
            '<w:pPr>'
            '<w:shd w:val="clear" w:color="auto" w:fill="F3F4F6"/>'
            '<w:spacing w:before="0" w:after="0" w:line="220" w:lineRule="auto"/>'
            '<w:ind w:left="200"/>'
            '</w:pPr>'
            '<w:r><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/>'
            '<w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr>'
            f'<w:t xml:space="preserve">{escaped}</w:t></w:r>'
            '</w:p>'
        )
    # Spacer after code block
    paras.append('<w:p><w:pPr><w:spacing w:after="80"/></w:pPr></w:p>')
    return "".join(paras)


def docx_table(rows):
    ncols = max(len(r) for r in rows)
    col_w = int(9000 / ncols)
    tbl_xml = [
        '<w:tbl>'
        '<w:tblPr>'
        '<w:tblW w:w="9000" w:type="dxa"/>'
        '<w:tblBorders>'
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '</w:tblBorders>'
        '</w:tblPr>'
    ]
    for r_idx, row in enumerate(rows):
        tbl_xml.append("<w:tr>")
        for c_idx in range(ncols):
            cell_txt = row[c_idx] if c_idx < len(row) else ""
            shd = '<w:shd w:val="clear" w:color="auto" w:fill="EFF6FF"/>' if r_idx == 0 else ""
            tbl_xml.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{col_w}" w:type="dxa"/>{shd}'
                '<w:tcMar><w:top w:w="80" w:type="dxa"/><w:bottom w:w="80" w:type="dxa"/>'
                '<w:left w:w="100" w:type="dxa"/><w:right w:w="100" w:type="dxa"/></w:tcMar></w:tcPr>'
                f'<w:p><w:pPr><w:spacing w:after="0"/></w:pPr>{docx_runs_xml(cell_txt, force_bold=(r_idx == 0))}</w:p>'
                '</w:tc>'
            )
        tbl_xml.append("</w:tr>")
    tbl_xml.append("</w:tbl>")
    tbl_xml.append('<w:p><w:pPr><w:spacing w:after="100"/></w:pPr></w:p>')
    return "".join(tbl_xml)


def write_docx(blocks, out_path):
    body = []
    for kind, content in blocks:
        if kind == "h1":
            body.append(docx_para(content, style="Heading1"))
        elif kind == "h2":
            body.append(docx_para(content, style="Heading2"))
        elif kind == "h3":
            body.append(docx_para(content, style="Heading3"))
        elif kind == "hr":
            body.append(
                '<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="6" w:space="1" w:color="E5E7EB"/></w:pBdr>'
                '<w:spacing w:after="120"/></w:pPr></w:p>'
            )
        elif kind == "code":
            body.append(docx_code_block(content))
        elif kind == "table":
            body.append(docx_table(content))
        elif kind == "ul":
            for item in content:
                body.append(docx_para(item, prefix="• ", indent_twips=420))
        elif kind == "ol":
            for idx, item in enumerate(content, 1):
                body.append(docx_para(item, prefix=f"{idx}. ", indent_twips=420))
        elif kind == "p":
            body.append(docx_para(content))

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'<w:body>{"".join(body)}'
        '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080"/></w:sectPr>'
        '</w:body></w:document>'
    )

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", CONTENT_TYPES_XML)
        zf.writestr("_rels/.rels", RELS_XML)
        zf.writestr("word/_rels/document.xml.rels", DOC_RELS_XML)
        zf.writestr("word/styles.xml", STYLES_XML)
        zf.writestr("word/document.xml", document_xml)


# ── HTML Writer (for direct browser preview & copy-paste to Google Docs) ──

def html_inline(text):
    out = []
    for style, chunk in parse_inline_runs(text):
        esc = html_escape(chunk)
        if style == "bold":
            out.append(f"<strong>{esc}</strong>")
        elif style == "italic":
            out.append(f"<em>{esc}</em>")
        elif style == "code":
            out.append(f"<code>{esc}</code>")
        else:
            out.append(esc)
    return "".join(out)


def write_html(blocks, title, out_path):
    parts = [
        "<!DOCTYPE html>",
        "<html lang='en'>",
        "<head>",
        "<meta charset='UTF-8'>",
        f"<title>{html_escape(title)}</title>",
        "<style>",
        "body { font-family: Arial, sans-serif; max-width: 850px; margin: 40px auto; line-height: 1.55; color: #1f2937; padding: 0 20px; }",
        "h1 { color: #111827; border-bottom: 2px solid #e5e7eb; padding-bottom: 8px; }",
        "h2 { color: #1d4ed8; margin-top: 28px; }",
        "h3 { color: #1e3a8a; margin-top: 20px; }",
        "table { border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 14px; }",
        "th, td { border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; }",
        "th { background: #eff6ff; font-weight: bold; }",
        "pre { background: #f3f4f6; border: 1px solid #e5e7eb; padding: 12px; border-radius: 4px; font-family: Consolas, monospace; font-size: 13px; overflow-x: auto; }",
        "code { background: #f3f4f6; padding: 1px 4px; border-radius: 3px; font-family: Consolas, monospace; font-size: 90%; }",
        "hr { border: none; border-top: 1px solid #e5e7eb; margin: 22px 0; }",
        "</style>",
        "</head>",
        "<body>",
    ]
    for kind, content in blocks:
        if kind == "h1":
            parts.append(f"<h1>{html_inline(content)}</h1>")
        elif kind == "h2":
            parts.append(f"<h2>{html_inline(content)}</h2>")
        elif kind == "h3":
            parts.append(f"<h3>{html_inline(content)}</h3>")
        elif kind == "hr":
            parts.append("<hr>")
        elif kind == "code":
            parts.append(f"<pre>{html_escape(content)}</pre>")
        elif kind == "table":
            parts.append("<table>")
            for r_idx, row in enumerate(content):
                tag = "th" if r_idx == 0 else "td"
                parts.append("<tr>" + "".join(f"<{tag}>{html_inline(c)}</{tag}>" for c in row) + "</tr>")
            parts.append("</table>")
        elif kind == "ul":
            parts.append("<ul>" + "".join(f"<li>{html_inline(it)}</li>" for it in content) + "</ul>")
        elif kind == "ol":
            parts.append("<ol>" + "".join(f"<li>{html_inline(it)}</li>" for it in content) + "</ol>")
        elif kind == "p":
            parts.append(f"<p>{html_inline(content)}</p>")
    parts.append("</body></html>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def convert_file(md_path, docx_path, html_path, title):
    with open(md_path, "r", encoding="utf-8") as f:
        raw = f.read()
    cleaned = clean_math_and_diagrams(raw)
    blocks = parse_markdown_blocks(cleaned)
    write_docx(blocks, docx_path)
    write_html(blocks, title, html_path)
    print(f"Converted {md_path} -> {docx_path} and {html_path} ({len(blocks)} blocks)")


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    docs = os.path.join(root, "docs")
    convert_file(
        os.path.join(docs, "REPORT.md"),
        os.path.join(docs, "REPORT.docx"),
        os.path.join(docs, "REPORT.html"),
        "K-Means FP16 Accelerator - Project Report",
    )
    convert_file(
        os.path.join(docs, "VIVA_QA.md"),
        os.path.join(docs, "VIVA_QA.docx"),
        os.path.join(docs, "VIVA_QA.html"),
        "K-Means FP16 Accelerator - Viva Q&A",
    )
