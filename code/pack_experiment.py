"""Build fixed-budget mixtures from disjoint, cached training documents."""
import json,hashlib
from pathlib import Path
import numpy as np
from prepare_experiment import ROOT,DOMAINS,sha,dump
MIXES={'B1':[.7,.3,0,0,0,0],'B2':[1/6]*6,'B3':[.14]*5+[.30]}
class Stream:
 def __init__(self,d,seed):
  self.ids=np.fromfile(ROOT/f'processed/cache/{d}.bin',dtype=np.uint16);self.off=np.load(ROOT/f'processed/cache/{d}.offsets.npy');self.rng=np.random.default_rng(seed);self.order=[];self.i=0;self.pending=np.empty(0,dtype=np.uint16);self.epochs=0
 def take(self,n):
  out=[];left=n
  while left:
   if not len(self.pending):
    if self.i==len(self.order):self.order=self.rng.permutation(len(self.off)-1);self.i=0;self.epochs+=1
    j=self.order[self.i];self.i+=1;self.pending=self.ids[self.off[j]:self.off[j+1]]
   k=min(left,len(self.pending));out.append(self.pending[:k]);self.pending=self.pending[k:];left-=k
  return np.concatenate(out)
def main():
 p=ROOT/'processed/packed';target=5_000_000_000
 dev=[np.memmap(ROOT/f'processed/cache/{d}_dev.bin',dtype=np.uint16,mode='r')[:1_000_000] for d in DOMAINS]
 with (p/'dev.bin').open('wb') as f:
  for offset in range(0,1_000_000,1024):
   for arr in dev:f.write(arr[offset:offset+1024].tobytes())
 for mix,weights in MIXES.items():
  if (p/f'{mix}.json').exists() and (p/f'{mix}.bin').stat().st_size==target*2:
   assert json.loads((p/f'{mix}.json').read_text())['weights']==dict(zip(DOMAINS,weights))
   print('PACK_ALREADY_COMPLETE',mix,flush=True);continue
  assert json.loads((ROOT/f'configs/{mix}.json').read_text())['weights']==weights
  print('PACK',mix,flush=True);streams={d:Stream(d,100+i) for i,d in enumerate(DOMAINS) if weights[i]};counts=np.zeros(6,dtype=np.int64);labels=[]
  with (p/f'{mix}.bin').open('wb') as f:
   done=0
   while done<target:
    # deterministic deficit scheduling at training-chunk resolution
    scores=[counts[i]/w if w else float('inf') for i,w in enumerate(weights)];i=int(np.argmin(scores));n=min(1024,target-done);f.write(streams[DOMAINS[i]].take(n).tobytes());counts[i]+=n;labels.append(i);done+=n
  label=np.asarray(labels,dtype=np.uint8);np.save(p/f'{mix}.domains.npy',label)
  consumed={}
  for seed in [42,43]:
   perm=np.random.default_rng([seed,0]).permutation(target//1024)
   consumed[str(seed)]={}
   for budget in [500_000_000,5_000_000_000]:
    chunks=(budget//262144)*256;cnt=np.bincount(label[perm[:chunks]],minlength=6);shares=cnt/cnt.sum();assert max(abs(shares-np.asarray(weights)))<.005
    consumed[str(seed)][str(budget)]=dict(tokens=int(chunks*1024),shares=dict(zip(DOMAINS,shares.tolist())))
  dump(p/f'{mix}.json',dict(target=target,sha256=sha(p/f'{mix}.bin'),weights=dict(zip(DOMAINS,weights)),actual_tokens=dict(zip(DOMAINS,counts.tolist())),exposure_epochs={d:s.epochs for d,s in streams.items()},consumed=consumed))
  print('PACK_COMPLETE',mix,flush=True)
if __name__=='__main__':main()
