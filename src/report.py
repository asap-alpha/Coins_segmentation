"""Assemble REPORT.md from the experiment CSVs, so every number is generated."""
import csv
import os

import common

RES = common.RESULTS
OUT = os.path.join(os.path.dirname(RES), 'report', 'REPORT.md')


def fmt(v):
    """Render a CSV value, rounding raw floats to 3 dp so tables stay readable."""
    s = str(v)
    try:
        f = float(s)
    except (TypeError, ValueError):
        return s
    if s.strip() == '' or ('.' not in s and 'e' not in s.lower()):
        return s
    return f'{round(f, 3):g}'


def table(name, cols=None, limit=None, sort_by=None, reverse=True):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return f'_[{name} not generated]_\n'
    rows = list(csv.DictReader(open(p)))
    if sort_by:
        rows.sort(key=lambda r: float(r[sort_by] or 0), reverse=reverse)
    if limit:
        rows = rows[:limit]
    if not rows:
        return '_[empty]_\n'
    cols = cols or list(rows[0].keys())
    out = ['| ' + ' | '.join(cols) + ' |',
           '|' + '|'.join('---' for _ in cols) + '|']
    for r in rows:
        out.append('| ' + ' | '.join(fmt(r.get(c, '')) for c in cols) + ' |')
    return '\n'.join(out) + '\n'


def dataset_summary():
    rows = common.load_manifest()
    from collections import Counter
    g = Counter(r['group'] for r in rows)
    s = Counter(r['surface'] for r in rows)
    lines = ['| group | images | purpose |', '|---|---|---|']
    purpose = {
        'B_baseline': 'clean, evenly lit reference frames',
        'B2_baseline_multi': 'multiple coins, separated',
        'G_background': 'background variation (10 distinct surfaces)',
        'I_illumination': 'illumination variation incl. a shadow boundary',
        'N_noise': 'low light, motion blur, coin clipped at frame edge',
        'S_size_variation': 'different denominations',
        'T_touching': 'touching and overlapping coins',
        'C_count': 'object-count ramp',
    }
    for k in sorted(g):
        lines.append(f'| `{k}` | {g[k]} | {purpose.get(k, "")} |')
    lines.append(f'| **total** | **{len(rows)}** | across {len(s)} surfaces |')
    return '\n'.join(lines) + '\n'


# The implementation files, in the order the pipeline uses them. The three
# document-build scripts (make_tex/make_docx/make_pdf) are not listed: they
# typeset this report rather than implement the vision system.
CODE_FILES = [
    ('common.py', 'dataset access, preprocessing, representations, morphology'),
    ('segmentation.py', 'thresholding, region growing (from scratch), K-means'),
    ('separate.py', 'distance transform + watershed splitting'),
    ('hough.py', 'edge-based circle detection, NMS, region agreement'),
    ('measure.py', 'shape filtering, measurement, millimetre calibration'),
    ('pipeline.py', 'representation/polarity search, end-to-end runners'),
    ('annotate.py', 'ground-truth annotation (assisted and manual)'),
    ('evaluate.py', 'IoU / precision / recall / F1, object matching'),
    ('experiments.py', 'the nine experiments'),
    ('figures.py', 'report figures'),
    ('report.py', 'assembles this document from the result CSVs'),
    ('run_batch.py', 'runs one configuration over the whole dataset'),
]


def code_appendix():
    """Full listing of every implementation file, for the printed report."""
    here = os.path.dirname(__file__)
    out, total = [], 0
    for name, what in CODE_FILES:
        src = open(os.path.join(here, name)).read().rstrip('\n')
        total += src.count('\n') + 1
        out.append(f'### `src/{name}`')
        out.append('')
        out.append(f'{what}.')
        out.append('')
        out.append('```python')
        out.append(src)
        out.append('```')
        out.append('')
    return f'The complete implementation follows: {len(CODE_FILES)} files, ' \
           f'{total} lines.\n\n' + '\n'.join(out)


if __name__ == '__main__':
    tmpl = open(os.path.join(os.path.dirname(__file__), 'report_template.md')).read()
    txt = tmpl
    txt = txt.replace('{{DATASET}}', dataset_summary())
    txt = txt.replace('{{CODE}}', code_appendix())
    txt = txt.replace('{{E1}}', table('E1_three_methods.csv'))
    txt = txt.replace('{{E2}}', table('E2_threshold_sweep.csv'))
    txt = txt.replace('{{E3_BEST}}', table('E3_region_growing.csv', sort_by='iou', limit=8))
    txt = txt.replace('{{E3}}', table('E3_region_growing.csv'))
    txt = txt.replace('{{E4}}', table('E4_kmeans_K.csv'))
    txt = txt.replace('{{E5}}', table('E5_filters.csv'))
    txt = txt.replace('{{E6}}', table('E6_counting.csv'))
    txt = txt.replace('{{E7}}', table('E7_measurement.csv', limit=15))
    txt = txt.replace('{{E8}}', table('E8_object_measurements.csv'))
    txt = txt.replace('{{E9}}', table('E9_kmeans_stability.csv'))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, 'w').write(txt)
    print('wrote', OUT, f'({len(txt)} chars)')
