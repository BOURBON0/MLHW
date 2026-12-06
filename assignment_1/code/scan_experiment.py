"""Stream full train corpus into the compiled 8-gram candidate checker."""
import subprocess,json
from prepare_experiment import ROOT,DOMAINS,dump
p=ROOT/'results/preparation'
with (p/'ngram_candidates.tsv').open('w') as out,(p/'ngram_scan.log').open('w') as err:
 proc=subprocess.Popen([str(p/'ngram_scan')],stdin=subprocess.PIPE,stdout=out,stderr=err,text=True)
 def send(kind,id,text):proc.stdin.write(kind+'\t'+id+'\t'+' '.join(text.split())+'\n')
 for label,folder in [('official',ROOT/'data/heldout'),('dev',ROOT/'processed/dev')]:
  for f in sorted(folder.glob('*.jsonl')):
   for i,line in enumerate(f.open()):send('E',f'{label}/{f.stem}/{i}',json.loads(line)['text'])
 for d in DOMAINS:
  print('SCAN',d,flush=True)
  for i,line in enumerate((ROOT/f'processed/train/{d}.jsonl').open()):send('T',f'{d}/{i}',json.loads(line)['text'])
 proc.stdin.close();assert proc.wait()==0
stats=dict(definition='ASCII lowercase word 8-grams; stable 64-bit rolling hash, candidates require text confirmation',all_pairs=0,pairs_20plus=0,coverage_50plus=0,coverage_80plus=0,top=[])
for l in (p/'ngram_candidates.tsv').open():
 a,b,n,e,t=l.strip().split('\t');n,e,t=map(int,[n,e,t]);r=n/max(1,e);stats['all_pairs']+=1;stats['pairs_20plus']+=n>=20
 stats['coverage_50plus']+=n>=20 and r>=.5;stats['coverage_80plus']+=n>=20 and r>=.8
 if n<20:continue
 stats['top'].append(dict(train=a,eval=b,shared=n,eval_grams=e,train_grams=t,eval_coverage=r));stats['top']=sorted(stats['top'],key=lambda x:x['eval_coverage'],reverse=True)[:40]
dump(p/'ngram_summary.json',stats)

import re
log=(p/"ngram_scan.log").read_text()
stats["all_pairs"]=int(re.search(r"total_pairs (\d+)",log).group(1))
stats["train_docs_with_any_ngram"]=int(re.search(r"train_docs_with_any_ngram (\d+)",log).group(1))
dump(p/"ngram_summary.json",stats)
