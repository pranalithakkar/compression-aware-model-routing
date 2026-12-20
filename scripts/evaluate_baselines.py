"""Paired baseline evaluation on a supplied, frozen router test split (CPU only)."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

VARIANTS = ('fp16', 'int4', 'small')
METRICS = ('energy_est_j', 'energy_j', 'e2e_s', 'ttft_s')


def read_jsonl(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').split('\n') if line.strip()]
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids) or not rows:
        raise ValueError(f'Duplicate IDs or empty input: {path}')
    return rows


def load_validated(root):
    root = Path(root)
    records = read_jsonl(root / 'data/subsets.jsonl')
    data = pd.DataFrame(records).set_index('id')
    data['subject'] = [r.get('meta', {}).get('subject') for r in records]
    for v in VARIANTS:
        rows = read_jsonl(root / 'cache' / f'{v}.jsonl')
        raw = read_jsonl(root / 'cache/raw' / f'{v}.jsonl')
        if any(type(r['correct']) is not bool for r in rows):
            raise ValueError(f'{v}: non-Boolean correctness')
        c = pd.DataFrame(rows).set_index('id')
        r = pd.DataFrame(raw).set_index('id')
        if set(c.index) != set(data.index) or set(r.index) != set(data.index):
            raise ValueError(f'{v}: ID mismatch')
        c, r = c.loc[data.index], r.loc[data.index]
        if not c.dataset.equals(data.dataset) or not r.dataset.equals(data.dataset) or not c.response_text.equals(r.response_text):
            raise ValueError(f'{v}: dataset or response mismatch')
        if not np.isfinite(c[list(METRICS)].to_numpy(float)).all() or (c[list(METRICS)] < 0).any().any() or (c.e2e_s <= 0).any() or (c.ttft_s > c.e2e_s).any():
            raise ValueError(f'{v}: invalid measurements')
        if (c.output_tokens > data.max_new_tokens).any():
            raise ValueError(f'{v}: token budget exceeded')
        for col in ('correct', *METRICS, 'response_text', 'parse_status', 'extraction_method', 'finish_reason'):
            data[f'{col}_{v}'] = c[col]
    return data


def select_ids(data, predictions):
    p = pd.read_csv(predictions, dtype={'id': str})
    if p.empty or not p.id.is_unique or not set(p.id).issubset(data.index):
        raise ValueError('Invalid prediction IDs')
    d = data.loc[p.id].copy()
    if 'dataset' in p and not np.array_equal(d.dataset.to_numpy(), p.dataset.to_numpy()):
        raise ValueError('Prediction dataset mismatch')
    return d


def outcomes(data):
    """Each policy yields per-prompt outcomes; random is the exact uniform expectation."""
    c = data[[f'correct_{v}' for v in VARIANTS]].to_numpy(bool)
    arrays = {'accuracy': c.astype(float), **{m: data[[f'{m}_{v}' for v in VARIANTS]].to_numpy(float) for m in METRICS}}
    energy = arrays['energy_est_j']
    feasible = np.where(c, energy, np.inf)
    choice = np.where(c.any(axis=1), feasible.argmin(axis=1), energy.argmin(axis=1))
    out = {}
    for j, v in enumerate(VARIANTS):
        out['always_'+v] = pd.DataFrame({m: a[:, j] for m,a in arrays.items()}, index=data.index)
    out['uniform_random_expected'] = pd.DataFrame({m:a.mean(axis=1) for m,a in arrays.items()}, index=data.index)
    out['oracle_min_prompt_energy'] = pd.DataFrame({m:a[np.arange(len(data)), choice] for m,a in arrays.items()}, index=data.index)
    return out


def summarize(data, policies):
    rows = []
    groups = [('all', np.ones(len(data), bool))] + [(str(k), data.dataset.eq(k).to_numpy()) for k in sorted(data.dataset.unique())]
    groups += [('mmlu/'+str(k), (data.dataset.eq('mmlu') & data.subject.eq(k)).to_numpy()) for k in sorted(data.loc[data.dataset.eq('mmlu'), 'subject'].dropna().unique())]
    for name, mask in groups:
        for policy, values in policies.items():
            rows.append({'group':name, 'policy':policy, 'n':int(mask.sum()), **values.iloc[mask].mean().to_dict()})
    return pd.DataFrame(rows)


def paired_ci(a, b, seed=0, n_boot=2000):
    """95% percentile bootstrap for paired mean difference, in input units."""
    if not a.index.equals(b.index) or len(a)==0:
        raise ValueError('Paired inputs must have the same nonempty ordered IDs')
    diff = (a-b).to_numpy(float)
    rng = np.random.default_rng(seed)
    samples = np.array([diff[rng.integers(0,len(diff),len(diff))].mean() for _ in range(n_boot)])
    return float(diff.mean()), *map(float,np.percentile(samples,[2.5,97.5]))


def pareto(points, cost='energy_est_j', accuracy='accuracy'):
    """Return nondominated rows, minimizing cost and maximizing accuracy."""
    if not np.isfinite(points[[cost,accuracy]].to_numpy(float)).all():
        raise ValueError('Nonfinite Pareto points')
    ordered = points.sort_values([cost,accuracy], ascending=[True,False])
    best = -np.inf
    keep = []
    for i, value in enumerate(ordered[accuracy]):
        if value > best:
            keep.append(i); best = value
    return ordered.iloc[keep].copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default='.')
    ap.add_argument('--predictions', required=True, help='Final held-out predictions.csv')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    root = Path(args.root)
    data = select_ids(load_validated(root), args.predictions)
    policies = outcomes(data)
    table = summarize(data, policies)
    out = Path(args.out); out.mkdir(parents=True,exist_ok=True)
    table.to_csv(out/'baselines.csv',index=False)
    data[['dataset']].to_csv(out/'evaluation_ids.csv')
    hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [root/'data/subsets.jsonl',Path(args.predictions),*[root/'cache'/f'{v}.jsonl' for v in VARIANTS]]}
    (out/'inputs.json').write_text(json.dumps(hashes,indent=2))
    print(table[table.group.eq('all')].to_string(index=False))

if __name__ == '__main__':
    main()
