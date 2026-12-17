"""Audit the original C3 joint criterion by seeded graph pairs, never by graph-steps."""
import argparse
from pathlib import Path
from .report_c3 import load, save


def requirements(folder):
    p = load(folder/"paired.csv")
    metrics = []
    for t in sorted(set(p.target)):
        for o in sorted(set(p[p.target==t].other)):
            group = p[(p.target==t) & (p.other==o)]
            def get(stage, field):
                r, = group[(group.stage==stage) & (group["field"]==field)]
                return r
            a = get("A","last")
            rec = bool(a.low > 0 and min(a.seed0, a.seed1)>0)
            safe = True
            record = dict(target=t, reference=o, base_graphs=a.n, recovery=rec,
                          A_delta=a.avg, A_low=a.low, A_high=a.high,
                          A0=a.seed0, A1=a.seed1)
            for stage in ("B","C"):
                k = get(stage,"kept")
                r = get(stage,"gain_kept")
                keep = min(k.seed0,k.seed1) >= 0
                coverage = min(r.common0,r.common1)*2 >= r.n
                progress = r.low>0
                safe = bool(safe and keep and coverage and progress)
                for key, value in dict(keep0=k.seed0,keep1=k.seed1,n0=r.common0,n1=r.common1,
                                      mean=r.avg,lo=r.low,hi=r.high,d0=r.seed0,d1=r.seed1).items():
                    record[stage+"_"+key] = value
            metrics.append(dict(**record, safety=safe, joint=rec and safe))
    return metrics


def main(folder):
    out = requirements(folder)
    save(folder/"joint.csv",out)
    for r in out:
        if r["reference"]=="now_scale":
            print(r["target"], r["joint"],*[round(v,4) for v in
                  [r[k] for k in ("A_delta","A_low","B_mean","B_lo","C_mean","C_lo")]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    main(parser.parse_args().folder)
