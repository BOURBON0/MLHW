"""Independent full scan of generated JSONL, not trusting the split manifests."""
import json
from prepare_experiment import ROOT,key,DOMAINS,dump
p=ROOT/'processed';sets={};counts={}
for label,folder in [('official',ROOT/'data/heldout'),('dev',p/'dev')]:
 s=set()
 for f in folder.glob('*.jsonl'):
  for line in f.open():s.add(key(json.loads(line)['text']))
 sets[label]=s
seen=set()
for d in DOMAINS:
 n=0
 for l in (p/f'train/{d}.jsonl').open():
  h=key(json.loads(l)['text']);assert h not in seen;assert h not in sets['dev'];assert h not in sets['official'];seen.add(h);n+=1
 counts[d]=n
assert not sets['dev']&sets['official']
dump(p/'manifests/exact_verification.json',dict(train_docs=counts,total_train=len(seen),dev=len(sets['dev']),official=len(sets['official']),train_dev_overlap=0,train_official_overlap=0,dev_official_overlap=0))
