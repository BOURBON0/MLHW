"""Verify full text n-grams before conservatively removing near-duplicate train documents."""
import json,re,os
import numpy as np
from prepare_experiment import ROOT,DOMAINS,dump,sha,key
p=ROOT/'processed';res=ROOT/'results/preparation';pairs={};refs={}
for label,folder in [('official',ROOT/'data/heldout'),('dev',p/'dev')]:
 for f in folder.glob('*.jsonl'):
  for i,l in enumerate(f.open()):refs[f'{label}/{f.stem}/{i}']=json.loads(l)['text']
def grams(t):
 w=re.findall(r'[a-z0-9_]+',t.lower(),flags=re.ASCII);return set(zip(*(w[i:] for i in range(8))))
for l in (res/'ngram_candidates.tsv').open():
 a,b,n,e,t=l.strip().split('\t')
 if int(n)>=20 and int(n)/max(1,int(e))>=.8:pairs.setdefault(a,[]).append(b)
removed={};excluded_hashes=set();evidence=[];stats=json.loads((p/'manifests/audit.json').read_text())
for d in DOMAINS:
 bad=set();textpath=p/f'train/{d}.jsonl'
 for i,l in enumerate(textpath.open()):
  ident=f'{d}/{i}'
  if ident not in pairs:continue
  text=json.loads(l)['text'];g=grams(text)
  for ref in pairs[ident]:
   eg=grams(refs[ref]);shared=len(g&eg)
   if shared>=20 and shared/max(1,len(eg))>=.8:
    bad.add(i);evidence.append(dict(train=ident,eval=ref,shared=shared,coverage=shared/len(eg),train_snippet=text[:300],eval_snippet=refs[ref][:300]))
 if bad:
  ids=np.memmap(p/f'cache/{d}.bin',dtype=np.uint16,mode='r');offset=np.load(p/f'cache/{d}.offsets.npy');new_offsets=[0]
  with textpath.open() as inp,textpath.with_suffix('.tmp').open('w') as out,(p/f'cache/{d}.tmp').open('wb') as binary,(p/f'manifests/{d}_removed.jsonl').open('w') as quarantine:
   for i,l in enumerate(inp):
    if i in bad:
     excluded_hashes.add(key(json.loads(l)['text']));quarantine.write(json.dumps(dict(original_train_id=f'{d}/{i}',text=json.loads(l)['text']))+'\n');continue
    a,b=offset[i:i+2];binary.write(ids[a:b].tobytes());new_offsets.append(new_offsets[-1]+int(b-a));out.write(l)
  del ids;os.replace(textpath.with_suffix('.tmp'),textpath);os.replace(p/f'cache/{d}.tmp',p/f'cache/{d}.bin');np.save(p/f'cache/{d}.offsets.npy',np.asarray(new_offsets,dtype=np.int64))
  stats[d]['pre_near_duplicate_train_docs']=stats[d]['train_docs'];stats[d]['train_docs']-=len(bad);stats[d]['train_tokens']=new_offsets[-1];stats[d]['train_sha256']=sha(textpath)
 removed[d]=len(bad)
manifest=p/'manifests/documents.jsonl'
with manifest.open() as inp,manifest.with_suffix('.tmp').open('w') as out:
 for line in inp:
  row=json.loads(line)
  if row['hash'] in excluded_hashes:row['split']='excluded_near_duplicate'
  out.write(json.dumps(row)+'\n')
os.replace(manifest.with_suffix('.tmp'),manifest)
split=json.loads((p/'manifests/split.json').read_text());split['documents_sha256_before_near_cleanup']=split['documents_sha256'];split['documents_sha256']=sha(manifest);dump(p/'manifests/split.json',split)
for row in stats.values():row['length_quantiles_scope']='before near-duplicate exclusion'
dump(p/'manifests/audit_before_near_cleanup.json',json.loads((p/'manifests/audit.json').read_text()));dump(p/'manifests/audit.json',stats)
dump(res/'near_duplicate_cleanup.json',dict(rule='verified ASCII 8-gram overlap >=20 and >=80% of evaluation unique 8-grams; remove train only, preserve eval',removed=removed,evidence=evidence))
