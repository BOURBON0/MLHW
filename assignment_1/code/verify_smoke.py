"""10M token continuous/resumed equivalence check; never launches formal runs."""
import json,subprocess,sys,shutil
from pathlib import Path
import numpy as np,torch
from prepare_experiment import ROOT,dump
p=ROOT/'results/preparation';sd=p/'smoke_dev';sd.mkdir(exist_ok=True)
lines=(ROOT/'processed/dev/fineweb.jsonl').read_text().splitlines()[:8];(sd/'fineweb.jsonl').write_text('\n'.join(lines)+'\n')
a=np.memmap(ROOT/'processed/cache/web.bin',dtype=np.uint16,mode='r');a[:2_000_000].tofile(p/'smoke_train.bin')
a=np.memmap(ROOT/'processed/cache/web_dev.bin',dtype=np.uint16,mode='r');a[:100_000].tofile(p/'smoke_val.bin')
base=[sys.executable,str(ROOT/'code/pretrain.py'),'--tokenizer',str(ROOT/'checkpoints/M1'),'--train',str(p/'smoke_train.bin'),'--val',str(p/'smoke_val.bin'),'--vals-dir',str(sd),'--tokens','1e7','--log-every','5','--eval-every','10','--bpb-every','20','--save-every','19','--max-val-chunks','32']
for name,extra in [('continuous',[]),('resumed',['--stop-after','19']),('resumed',['--resume',str(ROOT/'runs/smoke_resumed/checkpoint_19')])]:
 out=ROOT/f'runs/smoke_{name}';out.mkdir(parents=True,exist_ok=True)
 with (out/'stdout.log').open('a') as f:subprocess.run(base+['--out',str(out)]+extra,stdout=f,stderr=subprocess.STDOUT,check=True)
x=torch.load(ROOT/'runs/smoke_continuous/final/trainer_state.pt',map_location='cpu',weights_only=False)
y=torch.load(ROOT/'runs/smoke_resumed/final/trainer_state.pt',map_location='cpu',weights_only=False)
maxdiff=max((x['model'][k]-y['model'][k]).abs().max().item() for k in x['model']);assert maxdiff==0,maxdiff
assert x['sched']==y['sched'];assert x['step']==y['step']==38
from transformers import AutoTokenizer,AutoModelForCausalLM
tok=AutoTokenizer.from_pretrained(ROOT/'runs/smoke_resumed/final');m=AutoModelForCausalLM.from_pretrained(ROOT/'runs/smoke_resumed/final')
g=m.generate(**tok('Once upon a time',return_tensors='pt'),max_new_tokens=16,do_sample=False)
dump(p/'smoke_verification.json',dict(steps=x['step'],tokens=x['tokens'],max_weight_difference=maxdiff,scheduler_equal=True,generated=tok.decode(g[0]),finite_weights=all(torch.isfinite(v).all().item() for v in x['model'].values())))
