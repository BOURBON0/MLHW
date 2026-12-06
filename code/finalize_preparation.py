"""Produce readiness only when every prerequisite has completed successfully."""
import json,hashlib,subprocess,sys,datetime,csv,math
from pathlib import Path
from prepare_experiment import ROOT,sha,dump
p=ROOT/'results/preparation';processed=ROOT/'processed'
offline=json.loads((p/'offline_cache.json').read_text());assert offline['offline'] and offline['configs']==67
smoke=json.loads((p/'smoke_verification.json').read_text());assert smoke['max_weight_difference']==0 and smoke['finite_weights']
actual_smoke=[json.loads(l) for l in (ROOT/'runs/smoke_B1_ready/train_log.jsonl').read_text().splitlines()]
assert actual_smoke[-1].get('done') and actual_smoke[-1]['tokens']==9961472
assert all(math.isfinite(row[k]) for row in actual_smoke for k in ['train_ce','grad_norm','val_loss'] if k in row)
exact=json.loads((processed/'manifests/exact_verification.json').read_text());assert all(exact[k]==0 for k in ['train_dev_overlap','train_official_overlap','dev_official_overlap'])
cleanup=json.loads((p/'near_duplicate_cleanup.json').read_text())
scanlog=(p/'ngram_scan.log').read_text();assert 'COMPLETE scanned '+str(exact['total_train']+sum(cleanup['removed'].values())) in scanlog
m1=json.loads((p/'M1_eval.json').read_text())[0];assert set(m1['vals'])=={'fineweb','wiki','math','code','stories'};assert 'blimp' in m1['lmeval'] and 'mean' in m1['arithmetic']
files={}
for b in ['B1','B2','B3']:
 path=processed/f'packed/{b}.bin';meta=json.loads(path.with_suffix('.json').read_text());assert path.stat().st_size==10_000_000_000;assert sha(path)==meta['sha256'];files[str(path.relative_to(ROOT))]=meta['sha256']
for f in [processed/'packed/dev.bin',*sorted((ROOT/'code').glob('*.py')),*sorted((ROOT/'code').glob('*.cpp')),*sorted((ROOT/'configs').glob('*.json')),*sorted((ROOT/'data/heldout').glob('*.jsonl')),*sorted((ROOT/'checkpoints/M1').glob('*')),*sorted((processed/'manifests').glob('*.json')),*sorted((processed/'packed').glob('*.json')),*sorted((processed/'packed').glob('*.npy'))]:files[str(f.relative_to(ROOT))]=sha(f)
for name in ['environment.yml','requirements.lock.txt','requirements.in']:
 files['../environment/'+name]=sha(ROOT.parent/'environment'/name)
subprocess.run([sys.executable,'-m','pip','check'],check=True)
subprocess.run([sys.executable,'-m','pytest','-q',str(ROOT/'code/tests/test_preparation.py')],check=True)
dump(p/'provenance.json',files)
logs=[json.loads(l) for l in (ROOT/'runs/smoke_continuous/train_log.jsonl').read_text().splitlines()]
last=next(x for x in reversed(logs) if 'tok_per_s_train' in x)
result=dict(ready=True,completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),formal_training_started=False,exact_verification=exact,near_duplicate_removed=cleanup['removed'],smoke=smoke,M1=dict(bpc={k:v['bpc'] for k,v in m1['vals'].items()},blimp=m1['lmeval'],arithmetic=m1['arithmetic']),smoke_training_tokens_per_second=last['tok_per_s_train'],smoke_peak_memory_bytes=last['peak_memory_bytes'],provenance='provenance.json',actual_mixture_smoke=dict(tokens=actual_smoke[-1]['tokens'],completed=True),next_command='conda activate MLhw && python code/run_experiments.py --stage short')
audit=json.loads((processed/'manifests/audit.json').read_text())
with (p/'data_statistics.csv').open('w') as f:
 writer=csv.writer(f);writer.writerow(['domain','source_docs','train_docs','train_tokens','dev_docs','dev_tokens','exact_duplicates_removed','near_duplicates_removed'])
 for d,a in audit.items():writer.writerow([d,a['read'],a['train_docs'],a['train_tokens'],a['dev_docs'],a['dev_tokens'],a['duplicates'],cleanup['removed'][d]])
with (p/'M1_metrics.csv').open('w') as f:
 writer=csv.writer(f);writer.writerow(['metric','value'])
 for d,v in result['M1']['bpc'].items():writer.writerow([d+'_bpc',v])
 writer.writerow(['blimp',m1['lmeval']['blimp']]);writer.writerow(['arithmetic_mean',m1['arithmetic']['mean']])
dump(p/'readiness.json',result);print(json.dumps(result,indent=2,ensure_ascii=False))
