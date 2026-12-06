"""Auditable document-disjoint preparation. Run from any directory with MLhw Python."""
import hashlib,json,lzma,unicodedata,time,os
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parents[1]
DOMAINS=['web','synthetic','math','code','wiki','stories']
def norm(t):return ' '.join(unicodedata.normalize('NFKC',t).split())
def key(t):return hashlib.sha256(norm(t).encode()).hexdigest()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def main():
 os.environ.setdefault('RAYON_NUM_THREADS','16')
 p=ROOT/'processed'
 for d in ['train','dev','cache','packed','manifests']: (p/d).mkdir(parents=True,exist_ok=True)
 tk=Tokenizer.from_file(str(ROOT/'checkpoints/M1/tokenizer.json'))
 official={key(json.loads(l)['text']) for f in (ROOT/'data/heldout').glob('*.jsonl') for l in f.open()}
 seen=set();stats={};manifest=(p/'manifests/documents.jsonl').open('w')
 for domain in DOMAINS:
  print('AUDIT',domain,flush=True);src=ROOT/f'data/{domain}.jsonl.xz'
  counts=dict(source_sha256=sha(src),read=0,invalid=0,empty=0,duplicates=0,official_exact_removed=0,train_docs=0,dev_docs=0,train_tokens=0,dev_tokens=0)
  dev=[];offsets=[0];lens=[];chars=[]
  with lzma.open(src,'rt') as inp, (p/f'train/{domain}.jsonl').open('w') as out, (p/f'cache/{domain}.bin').open('wb') as binary:
   batch=[]
   def flush():
    if not batch:return
    encs=tk.encode_batch([x[1] for x in batch],add_special_tokens=False)
    for (h,t),enc in zip(batch,encs):
     ids=enc.ids+[2];binary.write(np.asarray(ids,dtype=np.uint16).tobytes());offsets.append(offsets[-1]+len(ids));counts['train_tokens']+=len(ids);counts['train_docs']+=1
     out.write(json.dumps({'text':t},ensure_ascii=False)+'\n');lens.append(len(ids));chars.append(len(t))
    batch.clear()
   for line in inp:
    counts['read']+=1
    try:t=json.loads(line)['text'];assert isinstance(t,str)
    except (ValueError,KeyError,AssertionError):counts['invalid']+=1;continue
    if not t.strip():counts['empty']+=1;continue
    h=key(t)
    if h in official:counts['official_exact_removed']+=1;continue
    if h in seen:counts['duplicates']+=1;continue
    seen.add(h);is_dev=int(hashlib.sha256(('MLhw-a1-split-v1:'+norm(t)).encode()).hexdigest(),16)%100==0
    manifest.write(json.dumps(dict(hash=h,domain=domain,split='dev' if is_dev else 'train'))+'\n')
    if is_dev:dev.append((h,t))
    else:batch.append((h,t))
    if len(batch)>=1000:flush()
   flush()
  np.save(p/f'cache/{domain}.offsets.npy',np.asarray(offsets,dtype=np.int64))
  dev.sort();ntok=0
  with (p/f'dev/{domain if domain!="web" else "fineweb"}.jsonl').open('w') as f,(p/f'cache/{domain}_dev.bin').open('wb') as b:
   for h,t in dev:
    if ntok>=1_000_000:break
    ids=tk.encode(t,add_special_tokens=False).ids+[2];ntok+=len(ids);b.write(np.asarray(ids,dtype=np.uint16).tobytes());f.write(json.dumps({'text':t},ensure_ascii=False)+'\n');counts['dev_docs']+=1
  counts['dev_candidates']=len(dev);counts['dev_tokens']=ntok
  counts['token_length_quantiles']=np.quantile(lens,[0,.25,.5,.75,.95,.99,1]).tolist()
  counts['char_length_quantiles']=np.quantile(chars,[0,.25,.5,.75,.95,.99,1]).tolist()
  counts['train_sha256']=sha(p/f'train/{domain}.jsonl');stats[domain]=counts;dump(p/'manifests/audit.json',stats)
  print(domain,counts,flush=True)
 manifest.close();dump(p/'manifests/split.json',dict(normalization='NFKC then whitespace collapse; original body preserved',split='int(SHA256(MLhw-a1-split-v1:+normalized_text),16)%100 == 0',global_unique=len(seen),official_hashes=len(official),cross_split_exact=0,documents_sha256=sha(p/'manifests/documents.jsonl')))
 with (p/'packed/dev.bin').open('wb') as f:
  for d in DOMAINS:
   a=np.memmap(p/f'cache/{d}_dev.bin',dtype=np.uint16,mode='r');f.write(a[:min(1_000_000,len(a))].tobytes())
 print('AUDIT_COMPLETE',flush=True)
if __name__=='__main__':main()
