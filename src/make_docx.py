"""Render report/REPORT.md to a Word .docx (headings, tables, figures, code)."""
import pathlib, re
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
MD = ROOT / 'report' / 'REPORT.md'
DOCX = ROOT / 'report' / 'REPORT.docx'
MAX_W = 6.2  # inches, fits A4 with 1" margins

# NB: the escape alternative must come first, so `\*` is consumed as a literal
# before the emphasis rules can treat its asterisk as a delimiter.
INLINE = re.compile(r'(\\.|\*\*.+?\*\*|(?<![*\\])\*[^*\n]+?(?<!\\)\*(?!\*)|`[^`]+`|\[[^\]]+\]\([^)]+\))')


def shade(cell, hexcolor):
    el = OxmlElement('w:shd')
    el.set(qn('w:fill'), hexcolor)
    cell._tc.get_or_add_tcPr().append(el)


def shade_par(par, hexcolor='F2F2F2'):
    el = OxmlElement('w:shd')
    el.set(qn('w:fill'), hexcolor)
    par._p.get_or_add_pPr().append(el)


def add_runs(par, text, bold=False, italic=False):
    """Parse **bold**, *italic*, `code`, [link](url) into runs; nesting allowed."""
    for tok in INLINE.split(text):
        if not tok:
            continue
        if len(tok) == 2 and tok.startswith('\\'):
            r = par.add_run(tok[1])
            r.bold, r.italic = bold, italic
        elif tok.startswith('**') and tok.endswith('**'):
            add_runs(par, tok[2:-2], True, italic)
        elif tok.startswith('`') and tok.endswith('`'):
            r = par.add_run(tok[1:-1])
            r.font.name = 'Consolas'
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(0xA0, 0x20, 0x20)
            r.bold, r.italic = bold, italic
        elif tok.startswith('[') and '](' in tok:
            r = par.add_run(re.match(r'\[([^\]]+)\]', tok).group(1))
            r.font.color.rgb = RGBColor(0x1A, 0x4F, 0x8A)
            r.bold, r.italic = bold, italic
        elif tok.startswith('*') and tok.endswith('*'):
            add_runs(par, tok[1:-1], bold, True)
        else:
            r = par.add_run(re.sub(r'\\([*_`\[\]\\])', r'\1', tok))
            r.bold, r.italic = bold, italic


def add_table(doc, rows):
    hdr = [c.strip() for c in rows[0].strip().strip('|').split('|')]
    body = [[c.strip() for c in r.strip().strip('|').split('|')] for r in rows[2:]]
    t = doc.add_table(rows=1, cols=len(hdr))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(hdr):
        cell = t.rows[0].cells[i]
        cell.text = ''
        add_runs(cell.paragraphs[0], h)
        for r in cell.paragraphs[0].runs:
            r.bold = True
        shade(cell, 'E8E8E8')
    for row in body:
        cells = t.add_row().cells
        for i, v in enumerate(row[:len(hdr)]):
            cells[i].text = ''
            add_runs(cells[i].paragraphs[0], v)
    for r in t.rows:
        for c in r.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(1)
                for run in p.runs:
                    run.font.size = Pt(8.5)
    doc.add_paragraph()


def add_image(doc, src):
    path = (MD.parent / src).resolve()
    if not path.exists():
        print(f'  ! missing figure: {src}')
        return False
    w, h = Image.open(path).size
    doc.add_picture(str(path), width=Inches(min(MAX_W, MAX_W)))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    return True


def take_item(lines, i):
    """Consume a list item plus its indented continuation lines."""
    buf = [lines[i]]
    i += 1
    while i < len(lines) and lines[i].strip() and lines[i][:1] in ' \t' and not re.match(
            r'^\s*([-*]\s|\d+\.\s|#|\||>|```|!\[)', lines[i]):
        buf.append(lines[i].strip()); i += 1
    return ' '.join(x.strip() for x in buf), i


def main():
    doc = Document()
    st = doc.styles['Normal']
    st.font.name = 'Georgia'
    st.font.size = Pt(10.5)
    st.paragraph_format.space_after = Pt(6)

    lines = MD.read_text().splitlines()

    # ---- title block: everything before the first horizontal rule, centred
    end = next(k for k, l in enumerate(lines) if l.strip() == '---')
    for l in [x.strip() for x in lines[:end] if x.strip()]:
        is_title = l.startswith('# ')
        par = doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_after = Pt(14 if is_title else 4)
        par.paragraph_format.space_before = Pt(10 if is_title else 0)
        add_runs(par, l.lstrip('# ').strip())
        for r in par.runs:
            r.font.size = Pt(19 if is_title else 11.5)
            r.bold = is_title
    doc.add_paragraph()

    i, n_img, n_tab = end + 1, 0, 0
    while i < len(lines):
        ln = lines[i]

        if ln.startswith('```'):                      # fenced code
            i += 1
            buf = []
            while i < len(lines) and not lines[i].startswith('```'):
                buf.append(lines[i]); i += 1
            p = doc.add_paragraph()
            r = p.add_run('\n'.join(buf))
            r.font.name = 'Consolas'
            r.font.size = Pt(8)
            p.paragraph_format.left_indent = Inches(0.25)
            i += 1
            continue

        if ln.startswith('>'):                        # blockquote / call-out
            buf = []
            while i < len(lines) and lines[i].startswith('>'):
                buf.append(lines[i].lstrip('> ').rstrip()); i += 1
            par = doc.add_paragraph()
            par.paragraph_format.left_indent = Inches(0.3)
            par.paragraph_format.right_indent = Inches(0.3)
            par.paragraph_format.space_before = Pt(8)
            par.paragraph_format.space_after = Pt(10)
            shade_par(par)
            add_runs(par, ' '.join(buf))
            for r in par.runs:
                r.font.size = Pt(9.5)
            continue

        m = re.match(r'!\[([^\]]*)\]\(([^)]+)\)', ln.strip())
        if m:
            n_img += add_image(doc, m.group(2)); i += 1; continue

        if ln.lstrip().startswith('|') and i + 1 < len(lines) and re.match(
                r'^\s*\|[\s:|-]+\|\s*$', lines[i + 1]):
            block = []
            while i < len(lines) and lines[i].lstrip().startswith('|'):
                block.append(lines[i]); i += 1
            add_table(doc, block); n_tab += 1; continue

        if ln.startswith('#'):
            lvl = len(ln) - len(ln.lstrip('#'))
            p = doc.add_heading('', level=min(lvl, 4))
            add_runs(p, ln.lstrip('#').strip())
            for r in p.runs:
                r.font.color.rgb = RGBColor(0x11, 0x11, 0x11)
                r.font.name = 'Georgia'
            i += 1; continue

        if re.match(r'^\s*[-*]\s+', ln):
            text, i = take_item(lines, i)
            p = doc.add_paragraph(style='List Bullet')
            p.paragraph_format.left_indent = Inches(0.3 + 0.25 * (len(ln) - len(ln.lstrip())) // 2)
            add_runs(p, re.sub(r'^\s*[-*]\s+', '', text))
            continue

        if re.match(r'^\s*\d+\.\s+', ln):
            text, i = take_item(lines, i)
            p = doc.add_paragraph(style='List Number')
            add_runs(p, re.sub(r'^\s*\d+\.\s+', '', text))
            continue

        if re.match(r'^\s*(\*\s*){3,}$|^\s*-{3,}\s*$|^\s*_{3,}\s*$', ln):
            i += 1; continue

        if not ln.strip():
            i += 1; continue

        # gather wrapped paragraph
        buf = [ln]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(
                r'^\s*([-*]\s|\d+\.\s|#|\||>|```|!\[)', lines[i]):
            buf.append(lines[i].strip()); i += 1
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_runs(p, ' '.join(x.strip() for x in buf))

    doc.save(DOCX)
    print(f'wrote {DOCX.name}: {n_img} figures, {n_tab} tables, '
          f'{DOCX.stat().st_size/1e6:.1f} MB')


if __name__ == '__main__':
    main()
