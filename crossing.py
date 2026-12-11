"""Bracket the earliest decision that excludes a prespecified minority-F1 target."""
import argparse
import csv
import json
from pathlib import Path

def classify(stages, threshold):
    # Numerical comparisons use a 1e-12 tolerance for the archived arithmetic.
    good=[i for i,(lower,_) in enumerate(stages) if lower>=threshold-1e-12]
    bad=[i for i,(_,upper) in enumerate(stages) if upper<threshold-1e-12]
    if not bad:
        assert len(stages)-1 in good
        return 'attained',None,None
    if bad[0]==0:
        return 'excluded_at_root',0,0
    if not good:
        return 'no_initial_witness',None,bad[0]
    first=max(good)+1
    last=min(bad)
    assert first<=last
    return ('localized' if first==last else 'bracketed'),first,last

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input',type=Path);ap.add_argument('output',type=Path)
    args=ap.parse_args()
    out=[]
    for tr in json.loads(args.input.read_text())['archive']:
        for threshold in (.25,.5,.75):
            for key in ('before','after'):
                group,lo,hi=classify(tr['stages_'+key],threshold)
                out.append(dict(dataset=tr['dataset'],method=tr['method'],threshold=threshold,
                                bounds=key,group=group,first_possible=lo,last_possible=hi))
    with args.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    from collections import Counter
    for threshold in (.25,.5,.75):
        for key in ('before','after'):
            print(threshold,key,dict(Counter(x['group'] for x in out if x['threshold']==threshold and x['bounds']==key)))
if __name__=='__main__':
    main()
