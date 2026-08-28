"""Run one configuration over the whole dataset and report detection/counting."""
import sys, csv, time
import cv2
import common, pipeline as P

def main(method='threshold_global', split=True, limit=None, verbose=True):
    rows = common.load_manifest()
    if limit: rows = rows[:limit]
    out, t0 = [], time.perf_counter()
    for r in rows:
        img = common.load(common.image_path(r))
        res = P.run(img, method=method, split=split)
        exp = int(r['expected_count'])
        out.append(dict(filename=r['filename'], group=r['group'], surface=r['surface'],
                        expected=exp, detected=res['count'],
                        representation=res['info']['representation'],
                        polarity=res['info']['polarity'],
                        shape_score=res['info']['shape_score'],
                        ms=round(res['ms_segment'] + res['ms_split'], 1),
                        touching=r['touching']))
        if verbose:
            ok = 'OK ' if res['count'] == exp else '   '
            print(f"{ok}{r['filename']:36s} exp={exp} got={res['count']:2d} "
                  f"{res['info']['representation']:>13} score={res['info']['shape_score']:.2f}")
    n = len(out); exact = sum(o['detected'] == o['expected'] for o in out)
    found = sum(o['detected'] > 0 for o in out)
    print(f"\n{method}: exact count {exact}/{n} ({100*exact/n:.0f}%)  "
          f"detected>=1 in {found}/{n}  total {time.perf_counter()-t0:.1f}s")
    return out

if __name__ == '__main__':
    m = sys.argv[1] if len(sys.argv) > 1 else 'threshold_global'
    res = main(m)
    with open(f'../results/batch_{m}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys())); w.writeheader(); w.writerows(res)
