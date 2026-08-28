"""Render report/REPORT.md to a print-ready PDF via headless Chrome."""
import base64, mimetypes, pathlib, re, subprocess, sys
import markdown

ROOT = pathlib.Path(__file__).resolve().parent.parent
MD = ROOT / 'report' / 'REPORT.md'
HTML = ROOT / 'report' / 'REPORT.html'
PDF = ROOT / 'report' / 'REPORT.pdf'
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'

CSS = """
@page { size: A4; margin: 20mm 18mm; }
body { font-family: "Palatino Linotype", Palatino, "Book Antiqua", Georgia, serif;
       font-size: 10.5pt; line-height: 1.5; color: #111; max-width: 100%; }
h1 { font-size: 19pt; margin: 0 0 4pt; line-height: 1.25; }
h2 { font-size: 14pt; margin: 20pt 0 6pt; padding-bottom: 3pt;
     border-bottom: 1px solid #bbb; page-break-after: avoid; }
h3 { font-size: 11.5pt; margin: 14pt 0 4pt; page-break-after: avoid; }
h4 { font-size: 10.5pt; margin: 11pt 0 3pt; font-style: italic; page-break-after: avoid; }
p { margin: 0 0 7pt; text-align: justify; }
code { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 8.8pt;
       background: #f2f2f2; padding: 1px 3px; border-radius: 2px; }
pre { background: #f7f7f7; border: 1px solid #e0e0e0; border-left: 3px solid #888;
      padding: 7pt 9pt; overflow-x: auto; page-break-inside: avoid; border-radius: 2px; }
pre code { background: none; padding: 0; font-size: 8.3pt; line-height: 1.4; }
table { border-collapse: collapse; width: 100%; margin: 9pt 0; font-size: 8.8pt;
        page-break-inside: avoid; }
th { background: #ececec; border: 1px solid #b8b8b8; padding: 4pt 6pt;
     text-align: left; font-weight: bold; }
td { border: 1px solid #ccc; padding: 3.5pt 6pt; vertical-align: top; }
tr:nth-child(even) td { background: #fafafa; }
img { max-width: 100%; height: auto; display: block; margin: 10pt auto;
      page-break-inside: avoid; border: 1px solid #ddd; }
blockquote { border-left: 3px solid #ccc; margin: 8pt 0; padding: 2pt 0 2pt 11pt; color: #444; }
ul, ol { margin: 0 0 7pt; padding-left: 20pt; }
li { margin-bottom: 3pt; }
hr { border: none; border-top: 1px solid #ccc; margin: 14pt 0; }
a { color: #1a4f8a; text-decoration: none; }
strong { font-weight: 600; }
"""


def embed(match):
    alt, src = match.group(1), match.group(2)
    path = (MD.parent / src).resolve()
    if not path.exists():
        print(f'  ! missing figure: {src}', file=sys.stderr)
        return match.group(0)
    mime = mimetypes.guess_type(path.name)[0] or 'image/jpeg'
    b64 = base64.b64encode(path.read_bytes()).decode()
    return f'![{alt}](data:{mime};base64,{b64})'


def main():
    text = MD.read_text()
    n_before = len(re.findall(r'!\[', text))
    text = re.sub(r'!\[([^\]]*)\]\(([^)]+)\)', embed, text)
    n_embedded = text.count('base64,')
    print(f'embedded {n_embedded}/{n_before} figures')

    body = markdown.markdown(
        text, extensions=['tables', 'fenced_code', 'sane_lists', 'attr_list'])
    HTML.write_text(
        '<!doctype html><html><head><meta charset="utf-8">'
        '<title>CSCD608 Question 4</title>'
        f'<style>{CSS}</style></head><body>{body}</body></html>')
    print(f'wrote {HTML.name} ({HTML.stat().st_size/1e6:.1f} MB)')

    subprocess.run([
        CHROME, '--headless', '--disable-gpu', '--no-pdf-header-footer',
        f'--print-to-pdf={PDF}', HTML.as_uri()
    ], check=True, capture_output=True, timeout=180)
    print(f'wrote {PDF.name} ({PDF.stat().st_size/1e6:.1f} MB)')


if __name__ == '__main__':
    main()
