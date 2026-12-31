"""Recompute paired test intervals and per-task pass rates from saved outputs."""
import collections
import json
from pathlib import Path
import numpy as np
from tasks import TASKS, check

ROOT = Path(__file__).resolve().parents[1]


def paired_bootstrap(base, rl, seed=20261210, repeats=2000):
    def group(rows):
        d=collections.defaultdict(list)
        for r in rows:d[(r['task'],r['id'])].append(r['passed'])
        return {k:float(np.mean(v)) for k,v in d.items()}
    b=group(base); r=group(rl); assert b.keys()==r.keys()
    rng=np.random.default_rng(seed); boot=np.zeros(repeats); observed=0
    for task in TASKS:
        keys=sorted(k for k in b if k[0]==task)
        diff=np.array([r[k]-b[k] for k in keys])
        observed+=diff.mean()/7
        for start in range(0,repeats,100):
            n=min(100,repeats-start)
            boot[start:start+n]+=diff[rng.integers(0,len(diff),size=(n,len(diff)))].mean(1)/7
    return dict(delta=float(observed),low=float(np.quantile(boot,.025)),high=float(np.quantile(boot,.975)),
                repeats=repeats,seed=seed,unit='paired prompt; stratified by task; sampling draws averaged within prompt',
                interpretation='Conditional on these fixed checkpoints and generation draws; excludes training-seed uncertainty.')



def read(path, n):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == 2100*n
    assert len({(x['id'], x['sample']) for x in rows}) == len(rows)
    for x in rows:
        assert x['checks'] == check(x, x['response'])
        assert x['passed'] == all(x['checks'].values())
    return rows


def main():
    protocol = json.loads((ROOT/'configs/protocol.json').read_text())
    for mode, suffix, n in [('greedy', '', 1), ('sample', '_sample', 4)]:
        base = read(ROOT.parent/f'assignment_2/results/test/SFT_B3{suffix}.jsonl', n)
        print(mode, ' | '.join(TASKS))
        for name in ['SFT', protocol['primary_model'], protocol['replicate_model']]:
            model = Path(name).name
            rows = base if name=='SFT' else read(ROOT/f'results/budget500/test/{model}_{mode}.jsonl', n)
            assert {(x['id'],x['sample'],x['prompt']) for x in rows} == {(x['id'],x['sample'],x['prompt']) for x in base}
            rates=[np.mean([x['passed'] for x in rows if x['task']==task]) for task in TASKS]
            print(model, ' '.join(f'{v:.2%}' for v in rates), f'overall {np.mean(rates):.2%}')
            if rows is not base:
                ci=paired_bootstrap(base, rows)
                print('Gain in percentage points and paired 95% interval', *(round(ci[k]*100, 2) for k in ('delta','low','high')))


if __name__ == '__main__':
    main()
