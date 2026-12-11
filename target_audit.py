"""Classify each archived last cut by the least change needed for a target F1."""
import argparse
import csv
import json
from pathlib import Path

def classify(r,target):
    if r['observed'] >= target:
        return 'achieved'
    if r['chosen_parent_best'] >= target:
        return 'same_parent_suffices'
    if r['any_parent_best'] >= target:
        return 'must_change_parent'
    return 'no_legal_last_cut'

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('records',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    selected=[r for r in json.loads(args.records.read_text())['records'] if r.get('K',0)>=3 and r.get('observed') is not None]
    assert len(selected)==89
    rows=[]
    for target in (.25,.5,.75):
        for r in selected:
            rows.append(dict(target=target,dataset=r['dataset'],method=r['method'],category=classify(r,target),
                             global_heaviest_attains=int(r['longest_global']>=target),
                             local_heaviest_attains=int(r['longest_within_parent']>=target)))
    with args.output.open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
    for target in (.25,.5,.75):
        for cat in ('achieved','same_parent_suffices','must_change_parent','no_legal_last_cut'):
            rs=[r for r in rows if r['target']==target and r['category']==cat]
            print(target,cat,len(rs), sum(r['global_heaviest_attains'] for r in rs),sum(r['local_heaviest_attains'] for r in rs))
if __name__=='__main__':
    main()
