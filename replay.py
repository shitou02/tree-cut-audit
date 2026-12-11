"""Recompute and verify legal ACC and the single-edge F1 certificates from archived trees."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'code'))
from tree_diagnostics import intervals, legal_prefix, legal_subsets, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', help='exact dataset key (default: all 42 trajectories)')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    archived = json.loads((ROOT/'results/f1-loss-intervals.json').read_text())['archive']
    manifest = json.loads((ROOT/'data/trajectory-index.json').read_text())
    legal_rows = json.loads((ROOT/'results/legal-native.json').read_text())['rows']
    expected = {(r['dataset'],r['method']):r for r in legal_rows}
    result = []
    with np.load(ROOT/'data/stages-trajectories.npz',allow_pickle=False) as trees:
        for idx, row in enumerate(manifest):
            if args.dataset and row['dataset'] != args.dataset:
                continue
            counts,sizes,edges,cuts = [trees[f't{idx}_{f}'] for f in ('counts','sizes','edges','cuts')]
            floor = int(row['minimum_size'])
            f1 = intervals(counts,sizes,edges,tuple(cuts),floor)
            for endpoint in ('lower','upper'):
                np.testing.assert_allclose([x[endpoint] for x in f1['losses']],
                                           [x[endpoint] for x in archived[idx]['losses']],atol=1e-10,rtol=0)
            record = dict(row,**f1)
            if (row['dataset'],row['method']) in expected:
                ref = expected[row['dataset'],row['method']]
                steps,_ = replay(len(counts),edges,cuts)
                prefix,parent = legal_prefix(counts,sizes,edges,steps,floor)
                assert prefix==ref['legal_prefix'] and parent==ref['legal_parent']
                relaxed = legal_subsets(counts,sizes,edges,1)[(1<<counts.shape[1])-1]
                assert relaxed==ref['unrestricted_root']
                record.update(legal_prefix=prefix,legal_parent=parent,unrestricted_root=relaxed)
            result.append(record)
    if not result:
        parser.error('No matching dataset key')
    args.output.write_text(json.dumps({'archive':result},indent=2,default=lambda v: v.item()))
    checked=sum('legal_prefix' in r for r in result)
    print(f'Verified {len(result)} F1 trajectories and {checked} legal ACC trajectories.')


if __name__=='__main__':
    main()
