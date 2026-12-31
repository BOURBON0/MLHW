"""Fixed training-only reward exploration probe; no optimization."""
import argparse
import collections
import json
import time
import torch
from transformers import AutoTokenizer
from chat import read_jsonl,prompt_ids
from experiment_utils import ROOT,dump,environment,fresh_directory,model_records,file_record,seed_everything
from gpu_guard import wait_for_memory
from model import load_any,pick_device
from rl import generate_group,response_statistics
from rewards import REWARDS
from tasks import TASKS,check,passed


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cpu',action='store_true');a=ap.parse_args()
    seed_everything(42);dev=pick_device(a.cpu);wait_for_memory(dev,extra_gib=4)
    out=fresh_directory(ROOT/'work/preparation/reward_probe');start=time.perf_counter()
    path=ROOT.parent/'assignment_2/checkpoints/SFT_B3';tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=load_any(path,dtype=torch.float32,device=dev).eval()
    args=argparse.Namespace(template='course',group=8,temperature=1.,top_p=1.,max_new_tokens=220)
    prompts=list(read_jsonl(str(ROOT/'work/preparation/reward_probe_prompts.jsonl')));records=[]
    dump(out/'provenance.json',dict(model=model_records(path),prompts=file_record(ROOT/'work/preparation/reward_probe_prompts.jsonl'),environment=environment(dev),seed=42,top_k=0,group=8,no_training=True))
    with (out/'generations.jsonl').open('w') as stream:
        for begin in range(0,len(prompts),32):
            batch=prompts[begin:begin+32]
            responses,stops,texts,official=generate_group(model,tok,[x['prompt'] for x in batch],args,dev)
            pr=[prompt_ids(tok,x['prompt']) for x in batch for _ in range(8)];ent=[]
            with torch.no_grad():
                for i in range(0,len(responses),32):
                    s=response_statistics(model,pr[i:i+32],responses[i:i+32],tok.pad_token_id,dev)
                    ent+=s['entropy'].cpu().tolist()
            for i,(response,text,stop) in enumerate(zip(responses,texts,stops)):
                ex=batch[i//8];row=dict(id=ex['id'],task=ex['task'],sample=i%8,response=text,course_response=official[i],
                   constraints=ex['constraints'],stopped=stop,passed=passed(ex,text),checks=check(ex,text),
                   entropy_nats=ent[i],generated_token_ids=response,words=len(text.split()),
                   rewards={name:fn(ex,text,stopped=stop) for name,fn in REWARDS.items()})
                records.append(row);stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            print('PROBE',min(begin+32,len(prompts)),'/',len(prompts),flush=True)
    result={}
    for task in TASKS:
        rs=[r for r in records if r['task']==task];groups=collections.defaultdict(list)
        for x in rs:groups[x['id']].append(x)
        result[task]=dict(n=len(rs),passed=sum(x['passed'] for x in rs)/len(rs),format_ok=sum(x['checks']['format_ok'] for x in rs)/len(rs),
            stopped=sum(x['stopped'] for x in rs)/len(rs),entropy=sum(x['entropy_nats'] for x in rs)/len(rs),
            rewards={name:dict(mean=sum(x['rewards'][name] for x in rs)/len(rs),
                     zero_variance_group_fraction=sum(max(x['rewards'][name] for x in g)-min(x['rewards'][name] for x in g)<1e-8 for g in groups.values())/len(groups)) for name in REWARDS})
    dump(out/'summary.json',dict(per_task=result,rows=len(records),prompt_count=len(prompts),seconds=time.perf_counter()-start,no_training=True,top_k=0))
    print('REWARD_PROBE_COMPLETE',len(records),flush=True)


if __name__=='__main__':main()
