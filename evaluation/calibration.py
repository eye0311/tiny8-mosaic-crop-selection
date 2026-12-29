"""Reliability bins for score >= 0.1, including false positives."""


def reliability(o,mask):
    s = o["score"]
    bins = []
    error = 0.
    total = 0
    for j in range(1,10):
        keep = mask & (s>=j/10) & (s<(j+1)/10 if j<9 else s<=1)
        count = int(keep.sum())
        conf = prec = None
        if count:
            conf = float(s[keep].mean())
            prec = float((o["match"][keep]>=0).mean())
            error += count*abs(conf-prec)
            total += count
        bins.append([j/10,count,conf,prec])
    assert total == (mask & (s>=.1)).sum()
    return dict(n=total,bins=bins,ece=error/total if total else None)
