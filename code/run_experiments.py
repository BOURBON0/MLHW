"""Sequential experiment runner; no training starts on import. Use --stage short or long."""
import argparse,json,subprocess,sys
from pathlib import Path
from prepare_experiment import ROOT,DOMAINS,dump,sha

def select():
 rows={}
 for b in ['B1','B2','B3']:
  rows[b]=[json.loads((ROOT/f'results/selection/{b}_short_s{s}.json').read_text())[0]['vals'] for s in [42,43]]
 ds=['fineweb','wiki','math','code','stories']
 means={b:{d:sum(r[d]['bpc'] for r in rs)/len(rs) for d in ds} for b,rs in rows.items()}
 scores={b:sum(means[b][d]/means['B1'][d] for d in ds)/5 for b in ['B2','B3']}
 best=min(scores,key=scores.get)
 if abs(scores['B2']-scores['B3'])/min(scores.values())<.01:best=min(['B2','B3'],key=lambda b:(means[b]['stories'],b))
 result=dict(selected=best,scores=scores,means=means,raw=rows);dump(ROOT/'results/selection/decision.json',result);return best

def run(stage):
 ready=json.loads((ROOT/'results/preparation/readiness.json').read_text());assert ready['ready'],ready
 provenance=json.loads((ROOT/'results/preparation/provenance.json').read_text())
 for relative,digest in provenance.items():
  assert sha(ROOT/relative)==digest, f'Prepared input or code changed: {relative}'
 (ROOT/'results/selection').mkdir(exist_ok=True)
 if stage=='short':jobs=[(b,s,500_000_000) for b in ['B1','B2','B3'] for s in [42,43]]
 else:jobs=[(b,42,5_000_000_000) for b in ['B1',select()]]
 for b,seed,tokens in jobs:
  cfg=json.loads((ROOT/f'configs/{b}.json').read_text())
  assert tokens==cfg['short_tokens' if stage=='short' else 'long_tokens']
  name=f'{b}_{stage}_s{seed}';out=ROOT/f'runs/{name}';out.mkdir(parents=True,exist_ok=False)
  cmd=[sys.executable,str(ROOT/'code/pretrain.py'),'--tokenizer',str(ROOT/'checkpoints/M1'),'--train',str(ROOT/f'processed/packed/{b}.bin'),'--val',str(ROOT/'processed/packed/dev.bin'),'--vals-dir',str(ROOT/'processed/dev'),'--out',str(out),'--tokens',str(tokens),'--lr',str(cfg['lr']),'--micro-bs',str(cfg['micro_bs']),'--accum',str(cfg['accum']),'--seq-len',str(cfg['seq_len']),'--seed',str(seed),'--log-every','50','--eval-every','200','--bpb-every','1000','--save-every','1000']
  with (out/'stdout.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
  if stage=='short':
   subprocess.run([sys.executable,str(ROOT/'code/evaluate.py'),'--models',str(out/'final'),'--vals-dir',str(ROOT/'processed/dev'),'--seq-len','512','--dtype','bf16','--out',str(ROOT/f'results/selection/{name}.json')],check=True)
 if stage=='short':print(select())
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['short','long'],required=True);run(ap.parse_args().stage)
