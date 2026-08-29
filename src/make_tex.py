"""Render report/REPORT.md to LaTeX and typeset it with pdflatex."""
import pathlib, re, shutil, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MD = ROOT / 'report' / 'REPORT.md'
TEXDIR = ROOT / 'report' / 'tex'
TEX = TEXDIR / 'REPORT.tex'
OUT = ROOT / 'report' / 'REPORT_latex.pdf'

# Figure captions, keyed by the alt text used in the Markdown. The document
# refers to figures by their F-number, and they do not appear in F order, so
# captions are unnumbered and carry the label explicitly.
CAPTIONS = {
    'Dataset': ('F1', 'The dataset. Representative frames from each capture group: '
                'surfaces, lighting, scale and multi-coin arrangements.'),
    'Pipeline stages': ('F7', 'Every stage of the pipeline on a single five-coin frame. '
                        'Panel 5 is the region-based mask, panel 8 the boundary-based result.'),
    'Separability': ('F2', 'Why appearance-based segmentation fails here. Coin and '
                     'background distributions overlap in intensity and chroma, and '
                     'separate only under relief features.'),
    'Three methods': ('F3', 'The three mandated methods on the same inputs: global '
                      'thresholding, region growing and K-means.'),
    'Touching': ('F5', 'Touching coins. Region-based segmentation returns one connected '
                 'component; the distance transform and Hough evidence separate them.'),
    'Measurements': ('F6', 'Measured objects with fitted diameters, after calibration '
                     'against the coin catalogue.'),
    'Illumination': ('F4', 'Uneven illumination. Global Otsu splits the lighting rather '
                     'than the object; adaptive thresholding recovers the coin.'),
}

UNICODE = {
    'σ': r'$\sigma$', 'π': r'$\pi$', 'μ': r'$\mu$', '×': r'$\times$',
    '≥': r'$\geq$', '≤': r'$\leq$', '≈': r'$\approx$', '±': r'$\pm$',
    '…': r'\ldots{}', '·': r'\textperiodcentered{}', '⌀': r'$\varnothing$',
    '“': "``", '”': "''", '‘': '`', '’': "'", '→': r'$\rightarrow$',
}
SPECIAL = {'&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_',
           '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}',
           '^': r'\textasciicircum{}', '\\': r'\textbackslash{}'}

INLINE = re.compile(r'(https?://[^\s)]+|\\.|\*\*.+?\*\*|(?<![*\\])\*[^*\n]+?(?<!\\)\*(?!\*)'
                    r'|`[^`]+`|\[[^\]]+\]\([^)]+\))')


def esc(s):
    """Escape LaTeX specials, then map Unicode to macros.

    Order matters: the Unicode replacements introduce backslashes and dollar
    signs of their own, which a subsequent escaping pass would mangle.
    """
    s = ''.join(SPECIAL.get(c, c) for c in s)
    for k, v in UNICODE.items():
        s = s.replace(k, v)
    return s


def esc_verb(s):
    """Escaping for \\texttt: keep it readable, allow line breaks at _ and /."""
    s = esc(s)
    return s.replace(r'\_', r'\_\allowbreak{}').replace('/', r'/\allowbreak{}')


def inline(text):
    out = []
    for tok in INLINE.split(text):
        if not tok:
            continue
        if tok.startswith('http://') or tok.startswith('https://'):
            out.append(r'\url{' + tok.rstrip('.,;') + '}')
        elif len(tok) == 2 and tok.startswith('\\'):
            out.append(esc(tok[1]))
        elif tok.startswith('**') and tok.endswith('**'):
            out.append(r'\textbf{' + inline(tok[2:-2]) + '}')
        elif tok.startswith('`') and tok.endswith('`'):
            out.append(r'\texttt{' + esc_verb(tok[1:-1]) + '}')
        elif tok.startswith('[') and '](' in tok:
            out.append(inline(re.match(r'\[([^\]]+)\]', tok).group(1)))
        elif tok.startswith('*') and tok.endswith('*'):
            out.append(r'\emph{' + inline(tok[1:-1]) + '}')
        else:
            out.append(esc(tok))
    return ''.join(out)


def natural_width(widths):
    """Estimated table width as a fraction of \\linewidth at \\footnotesize."""
    return sum(w * 0.0098 + 0.026 for w in widths)


def colspec(widths):
    """Choose a column layout from per-column maximum content lengths.

    Short columns get their natural width (l); only genuinely long text columns
    are wrapped in p{}, sharing whatever width the short ones leave over. If
    that leftover is too small to be usable, the caller shrinks the table.
    """
    # empirical, for \footnotesize on this geometry: per-character fraction of
    # \linewidth, plus the 2*\tabcolsep gutter each column carries
    CH, GUT, AVAIL = 0.0098, 0.026, 0.97
    longcols = [i for i, w in enumerate(widths) if w > 24]
    if not longcols:
        return 'l' * len(widths)
    fixed = sum(widths[i] * CH + GUT for i in range(len(widths)) if i not in longcols)
    spare = AVAIL - fixed
    if spare < 0.16 * len(longcols):            # nothing sensible left to give
        return 'l' * len(widths)
    share = sum(widths[i] for i in longcols)
    spec = ''
    for i, w in enumerate(widths):
        if i in longcols:
            spec += r'>{\raggedright\arraybackslash}p{%.3f\linewidth}' % (
                spare * w / share)
        else:
            spec += 'l'
    return spec


def emit_table(block, out):
    cells = [[c.strip() for c in r.strip().strip('|').split('|')] for r in block]
    hdr, body = cells[0], cells[2:]
    ncol = len(hdr)
    body = [r[:ncol] + [''] * (ncol - len(r)) for r in body]
    widths = [max(len(r[k]) for r in [hdr] + body) or 1 for k in range(ncol)]
    spec = colspec(widths)

    head = ' & '.join(r'\textbf{%s}' % inline(h) for h in hdr) + r' \\'
    rows = [' & '.join(inline(c) for c in r) + r' \\' for r in body]

    # A tabular cannot break across pages: a long one silently runs off the
    # bottom edge. Anything tall enough to risk that becomes a longtable.
    if len(body) > 18:
        out.append(r'\begin{center}')
        out.append(r'\footnotesize' if ncol > 7 else r'\small')
        out += [r'\begin{longtable}{' + spec + '}',
                r'\toprule', head, r'\midrule', r'\endfirsthead',
                r'\toprule', head, r'\midrule', r'\endhead',
                r'\midrule',
                r'\multicolumn{%d}{r}{\itshape continued on next page}\\' % ncol,
                r'\endfoot', r'\bottomrule', r'\endlastfoot']
        out += rows
        out.append(r'\end{longtable}')
        out.append(r'\end{center}')
        return

    tab = [r'\begin{tabular}{' + spec + '}', r'\toprule', head, r'\midrule']
    tab += rows
    tab += [r'\bottomrule', r'\end{tabular}']

    # A table far wider than the text block would be shrunk to unreadable size,
    # so it gets a landscape page of its own instead.
    # Only when the layout fell back to plain columns: p{} tables wrap to fit
    # and never get shrunk, so they gain nothing from being turned sideways.
    wide = 'p{' not in spec and natural_width(widths) > 1.45
    if wide:
        out.append(r'\begin{landscape}')
    out.append(r'\begin{table}[H]')
    out.append(r'\centering')
    out.append(r'\footnotesize' if ncol > 7 else r'\small')
    # Shrink only if the table is genuinely wider than the text block; the
    # \ifdim guard means a narrow table is never blown up to fill the width.
    out.append(r'\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%')
    out += tab
    out.append('}')
    out.append(r'\end{table}')
    if wide:
        out.append(r'\end{landscape}')


def convert(md):
    lines = md.splitlines()
    out, i = [], 0
    # ---- title block: everything before the first horizontal rule
    end = next(k for k, l in enumerate(lines) if l.strip() == '---')
    head = [l.strip() for l in lines[:end] if l.strip()]
    title = next(l for l in head if l.startswith('# ')).lstrip('# ').strip()
    rest = [l for l in head if not l.startswith('# ')]
    inst, course, exam = rest[0], rest[1], rest[2]
    author = rest[3]
    examiner = rest[4] if len(rest) > 4 else ''

    out += [r'\begin{titlepage}', r'\centering', r'\vspace*{3.2cm}',
            r'{\large\scshape ' + inline(inst) + r'\par}',
            r'\vspace{1.6em}',
            r'{\Large ' + inline(course) + r'\par}',
            r'\vspace{0.5em}',
            r'{\large ' + inline(exam) + r'\par}',
            r'\vspace{2.6em}',
            r'\rule{\linewidth}{0.5pt}\vspace{1.2em}',
            r'{\huge\bfseries ' + inline(title) + r'\par}',
            r'\vspace{1.2em}\rule{\linewidth}{0.5pt}',
            r'\vspace{2.8em}',
            r'{\large ' + inline(author) + r'\par}',
            r'\vspace{1.0em}',
            r'{\normalsize ' + inline(examiner) + r'\par}',
            r'\vfill', r'\end{titlepage}',
            r'\begingroup\setlength{\parskip}{0pt}',
            r'\tableofcontents', r'\endgroup', r'\newpage']
    i = end + 1

    while i < len(lines):
        ln = lines[i]

        if ln.startswith('```'):
            lang = ln[3:].strip()
            i += 1
            buf = []
            while i < len(lines) and not lines[i].startswith('```'):
                buf.append(lines[i]); i += 1
            if lang == 'python':
                # listings, not fancyvrb: the appendix files run to hundreds of
                # lines and must break across pages and wrap long lines.
                out.append(r'\begin{lstlisting}[style=pycode]')
                out += buf
                out.append(r'\end{lstlisting}')
            else:
                out.append(r'\begin{Verbatim}[fontsize=\small,frame=leftline,'
                           r'framerule=1.2pt,rulecolor=\color{codeline},'
                           r'xleftmargin=1.2em,framesep=8pt]')
                out += buf
                out.append(r'\end{Verbatim}')
            i += 1; continue

        m = re.match(r'!\[([^\]]*)\]\(([^)]+)\)', ln.strip())
        if m:
            alt, src = m.group(1), m.group(2)
            path = (MD.parent / src).resolve()
            label, cap = CAPTIONS.get(alt, ('', alt))
            out += [r'\begin{figure}[htbp]', r'\centering',
                    r'\includegraphics[width=\linewidth,'
                    r'height=0.46\textheight,keepaspectratio]{%s}' % path.as_posix(),
                    r'\caption*{\small\textbf{Figure %s.} %s}' % (label, esc(cap)),
                    r'\end{figure}']
            i += 1; continue

        if ln.lstrip().startswith('|') and i + 1 < len(lines) and re.match(
                r'^\s*\|[\s:|-]+\|\s*$', lines[i + 1]):
            blk = []
            while i < len(lines) and lines[i].lstrip().startswith('|'):
                blk.append(lines[i]); i += 1
            emit_table(blk, out); continue

        if ln.startswith('>'):
            buf = []
            while i < len(lines) and lines[i].startswith('>'):
                buf.append(lines[i].lstrip('> ').rstrip()); i += 1
            out += [r'\begin{quotebox}', inline(' '.join(buf)), r'\end{quotebox}']
            continue

        if ln.startswith('#'):
            lvl = len(ln) - len(ln.lstrip('#'))
            body = ln.lstrip('#').strip()
            # Headings carry their own numbers and the prose cross-references
            # them, so LaTeX numbering is suppressed and the number kept literal.
            cmd = {2: 'section', 3: 'subsection', 4: 'subsubsection'}.get(lvl, 'paragraph')
            out.append(r'\%s*{%s}' % (cmd, inline(body)))
            out.append(r'\addcontentsline{toc}{%s}{%s}' % (cmd, inline(body)))
            i += 1; continue

        if re.match(r'^\s*(\*\s*){3,}$|^\s*-{3,}\s*$', ln):
            i += 1; continue

        if not ln.strip():
            i += 1; continue

        # ---- lists: gather consecutive items with their continuation lines
        if re.match(r'^\s*([-*]|\d+\.)\s+', ln):
            ordered = bool(re.match(r'^\s*\d+\.\s+', ln))
            env = 'enumerate' if ordered else 'itemize'
            start = len(out)
            out.append(r'\begin{%s}' % env)
            while i < len(lines) and re.match(r'^\s*([-*]|\d+\.)\s+', lines[i]):
                buf = [re.sub(r'^\s*([-*]|\d+\.)\s+', '', lines[i])]
                i += 1
                while i < len(lines) and lines[i].strip() and lines[i][:1] in ' \t' \
                        and not re.match(r'^\s*([-*]|\d+\.)\s|^\s*(#|\||```|!\[)', lines[i]):
                    buf.append(lines[i].strip()); i += 1
                out.append(r'\item ' + inline(' '.join(buf)))
                while i < len(lines) and not lines[i].strip():   # blank between items
                    j = i
                    while j < len(lines) and not lines[j].strip():
                        j += 1
                    if j < len(lines) and re.match(r'^\s*([-*]|\d+\.)\s+', lines[j]):
                        i = j
                    break
            out.append(r'\end{%s}' % env)
            # A list holding URLs (the references) needs looser justification,
            # since a long URL cannot always be broken at the margin.
            if any(r'\url{' in l for l in out[start:]):
                out.insert(start, r'\begingroup\sloppy')
                out.append(r'\endgroup')
            continue

        buf = [ln]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(
                r'^\s*([-*]\s|\d+\.\s|#|\||>|```|!\[)', lines[i]):
            buf.append(lines[i].strip()); i += 1
        out.append(inline(' '.join(x.strip() for x in buf)))
        out.append('')

    return '\n'.join(out)


PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[a4paper,margin=2.4cm,top=2.6cm,bottom=2.6cm]{geometry}
\usepackage{microtype}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{graphicx}
\usepackage{float}
% Figures float to the top/bottom of a nearby page rather than being pinned
% exactly in place, which otherwise leaves the bottom half of a page blank
% whenever the next figure will not fit. placeins keeps them in their section.
\usepackage[section]{placeins}
\renewcommand{\topfraction}{0.85}
\renewcommand{\bottomfraction}{0.7}
\renewcommand{\textfraction}{0.12}
\renewcommand{\floatpagefraction}{0.7}
\usepackage{fancyvrb}
\usepackage{upquote}
\usepackage{listings}
\usepackage{xcolor}
\usepackage[most]{tcolorbox}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{xurl}
\usepackage{pdflscape}

\definecolor{codeline}{gray}{0.55}
% Style for the source-code appendix: numbered, wrapped, breaks across pages.
\lstdefinestyle{pycode}{
  language=Python,
  basicstyle=\ttfamily\scriptsize,
  numbers=left, numberstyle=\tiny\color{black!45}, numbersep=8pt,
  breaklines=true, breakatwhitespace=false,
  % NB: a \textcolor inside postbreak breaks listings' line-breaking
  % machinery (Missing number / Improper `at' size); keep it plain.
  postbreak=\mbox{$\hookrightarrow$}, breakindent=12pt,
  keywordstyle=\bfseries, commentstyle=\itshape\color{black!55},
  stringstyle=\color{black!70},
  showstringspaces=false, tabsize=4,
  frame=leftline, framerule=0.8pt, rulecolor=\color{black!25},
  xleftmargin=16pt, framexleftmargin=16pt,
  columns=fullflexible, keepspaces=true, upquote=true,
  aboveskip=9pt, belowskip=9pt
}
\definecolor{quotebg}{gray}{0.955}
\definecolor{quoterule}{gray}{0.45}

\setlist{itemsep=2pt,parsep=2pt,topsep=4pt}
\renewcommand{\arraystretch}{1.18}
\setlength{\parskip}{0.55em}
\setlength{\parindent}{0pt}
\linespread{1.06}
\setlength{\emergencystretch}{3em}

\titleformat{\section}{\normalfont\Large\bfseries}{}{0pt}{}[\vspace{-0.6em}\rule{\linewidth}{0.4pt}]
\titleformat{\subsection}{\normalfont\large\bfseries}{}{0pt}{}
\titleformat{\subsubsection}{\normalfont\normalsize\bfseries\itshape}{}{0pt}{}
\titlespacing*{\section}{0pt}{1.8em}{0.8em}
\titlespacing*{\subsection}{0pt}{1.4em}{0.5em}

\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\itshape Segmentation and Measurement of Ghanaian Coins}
\fancyhead[R]{\small\thepage}
\renewcommand{\headrulewidth}{0.4pt}

% NB: framed's \snugshade leaks its fill colour into all following text
% (every page after the box rendered in near-white). tcolorbox scopes it.
\newtcolorbox{quotebox}{
  colback=black!4, colframe=black!22, boxrule=0.4pt, arc=2pt,
  left=9pt, right=9pt, top=7pt, bottom=7pt,
  breakable, before skip=8pt, after skip=10pt, fontupper=\small
}

\begin{document}
"""


def main():
    TEXDIR.mkdir(parents=True, exist_ok=True)
    TEX.write_text(PREAMBLE + convert(MD.read_text()) + '\n\\end{document}\n')
    print(f'wrote {TEX.relative_to(ROOT)}')

    for run in (1, 2):                       # twice, for the table of contents
        r = subprocess.run(['pdflatex', '-interaction=nonstopmode',
                            '-halt-on-error', '-file-line-error', 'REPORT.tex'],
                           cwd=TEXDIR, capture_output=True, text=True)
        if r.returncode:
            tail = [l for l in r.stdout.splitlines()
                    if re.search(r'^\./|!|Error', l)][-25:]
            print(f'pdflatex failed on run {run}:\n' + '\n'.join(tail))
            sys.exit(1)
    shutil.copy(TEXDIR / 'REPORT.pdf', OUT)

    warn = [l for l in (TEXDIR / 'REPORT.log').read_text(errors='ignore').splitlines()
            if 'Overfull' in l or 'Underfull' in l]
    print(f'wrote {OUT.name} ({OUT.stat().st_size/1e6:.1f} MB), '
          f'{len(warn)} over/underfull boxes')


if __name__ == '__main__':
    main()
