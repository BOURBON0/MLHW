"""Length-normalized on-policy group-centered policy gradient for Assignment 3.

Every rollout is fresh; exactly one optimizer update follows the complete group.
This is not token-ratio PPO. Initial SFT reference stays fp32 and frozen; sampled
k3 KL is computed per response token before any averaging. Existing runs fail.
"""
import argparse
import collections
import gzip
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from chat import prompt_ids,decode_new,read_jsonl
from eval_sft import generate as eval_generate,details
from experiment_utils import ROOT,dump,environment,file_record,model_records,code_records,fresh_directory,seed_everything,sync
from gpu_guard import wait_for_memory
from model import load_any,pick_device
from rewards import REWARDS
from tasks import TASKS,check,passed


class PromptSampler:
    def __init__(self,rows,seed,distribution='original'):
        self.rows=rows;self.rng=random.Random(seed);self.distribution=distribution
        self.members={t:[i for i,r in enumerate(rows) if r['task']==t] for t in TASKS}
        self.queues={};self.cursor={};self.cycles=collections.Counter();self.schedule=[];self.schedule_cursor=0
        if distribution=='focus' and any(not v for v in self.members.values()):raise ValueError('Focus needs every task')
        if distribution not in ['original','focus']:raise ValueError(distribution)
        self.members['all']=list(range(len(rows)))

    def take_one(self,key):
        if key not in self.queues or self.cursor[key]==len(self.queues[key]):
            q=list(self.members[key]);self.rng.shuffle(q);self.queues[key]=q;self.cursor[key]=0;self.cycles[key]+=1
        index=self.queues[key][self.cursor[key]];self.cursor[key]+=1
        return self.rows[index]

    def next(self,n):
        if self.distribution=='original':return [self.take_one('all') for _ in range(n)]
        result=[]
        for _ in range(n):
            if self.schedule_cursor==len(self.schedule):
                counts={t:40 if t=='keywords' else 80 if t=='combo' else 8 for t in TASKS}
                self.schedule=[t for t in TASKS for _ in range(counts[t])];self.rng.shuffle(self.schedule);self.schedule_cursor=0
            task=self.schedule[self.schedule_cursor];self.schedule_cursor+=1;result.append(self.take_one(task))
        return result


def center_rewards(rewards,group):
    if group<2 or rewards.numel()%group:raise ValueError('Invalid group layout')
    g=rewards.reshape(-1,group)
    return (g-g.mean(1,keepdim=True)).reshape(-1),g.std(1,unbiased=False)


def response_statistics(model,prompts,responses,pad_id,device,entropy_gradient=False,need_entropy=True):
    if len(prompts)!=len(responses) or not prompts:raise ValueError('Empty or mismatched batch')
    n=max(len(p)+len(r) for p,r in zip(prompts,responses))
    if any(not p or not r for p,r in zip(prompts,responses)):raise ValueError('Empty prompt or response')
    ids=torch.full((len(prompts),n),pad_id,dtype=torch.long,device=device)
    attention=torch.zeros_like(ids);mask=torch.zeros_like(ids,dtype=torch.bool)
    for i,(p,r) in enumerate(zip(prompts,responses)):
        seq=p+r;ids[i,:len(seq)]=torch.tensor(seq,device=device);attention[i,:len(seq)]=1;mask[i,len(p):len(seq)]=True
    with torch.autocast(device_type=str(device).split(':')[0],dtype=torch.bfloat16):
        logits=model(input_ids=ids,attention_mask=attention,use_cache=False).logits[:,:-1]
    logp=F.log_softmax(logits.float(),dim=-1)
    target=logp.gather(-1,ids[:,1:].unsqueeze(-1)).squeeze(-1)
    m=mask[:,1:];counts=m.sum(1)
    mean=(target*m).sum(1)/counts
    if need_entropy:
        e=logp if entropy_gradient else logp.detach()
        entropy=(-(e.exp()*e).sum(-1)*m).sum(1)/counts
    else:entropy=None
    return dict(token_logp=target,mask=m,lengths=counts,mean_logp=mean,entropy=entropy)


def micro_objective(policy,reference,advantages,beta,eta,total):
    n=len(advantages)
    pg=-(advantages.detach()*policy['mean_logp']).sum()/total
    d=torch.where(policy['mask'],reference['token_logp'].detach()-policy['token_logp'],0.)
    per_token=torch.expm1(d)-d
    per_response=(per_token*policy['mask']).sum(1)/policy['lengths']
    kl=per_response.sum()/total
    ent=policy['entropy'].sum()/total
    return pg+beta*kl-eta*ent,dict(pg=pg,kl=kl,entropy=ent,kl_per_response=per_response)


@torch.no_grad()
def generate_group(model,tok,prompts,args,device):
    model.eval()
    wait_for_memory(device,extra_gib=4)
    namespace=argparse.Namespace(template=args.template,temperature=args.temperature,top_p=args.top_p,
                                top_k=0,n=args.group,max_new_tokens=args.max_new_tokens)
    sequences,widths=eval_generate(model,tok,prompts,namespace)
    responses=[];stopped=[];raw=[];official=[]
    for i in range(len(prompts)):
        for k in range(args.group):
            seq=sequences[i,k,widths[i]:].tolist();stop=tok.eos_token_id in seq
            if stop:seq=seq[:seq.index(tok.eos_token_id)+1]
            responses.append(seq);stopped.append(stop);raw.append(tok.decode(seq,skip_special_tokens=True).strip())
            official.append(decode_new(tok,[seq],[0])[0])
    return responses,stopped,raw,official


def save_checkpoint(model,tok,path):
    old=model.config.use_cache;model.config.use_cache=True
    try:model.save_pretrained(path);tok.save_pretrained(path)
    finally:model.config.use_cache=old


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['model','prompts','val','out']:p.add_argument('--'+name,required=True)
    p.add_argument('--reward',choices=list(REWARDS),default='dense')
    p.add_argument('--distribution',choices=['original','focus'],default='original')
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--prompts-per-step',type=int,default=32)
    p.add_argument('--group',type=int,default=8)
    p.add_argument('--lr',type=float,default=5e-5)
    p.add_argument('--warmup-steps',type=int,default=5)
    p.add_argument('--temperature',type=float,default=1.0)
    p.add_argument('--top-p',type=float,default=1.0)
    p.add_argument('--template',choices=['course'],default='course')
    p.add_argument('--max-new-tokens',type=int,default=220)
    p.add_argument('--micro-bs',type=int,default=32)
    p.add_argument('--kl-coef',type=float,default=0)
    p.add_argument('--entropy-coef',type=float,default=0)
    p.add_argument('--advantage',choices=['mean'],default='mean')
    p.add_argument('--inner-epochs',type=int,choices=[1],default=1)
    p.add_argument('--eval-every',type=int,default=40)
    p.add_argument('--save-every',type=int,default=40)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--baseline-summary',default=None)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--cpu',action='store_true')
    a=p.parse_args()
    if min(a.steps,a.prompts_per_step,a.group-1,a.micro_bs,a.lr,a.max_new_tokens,a.eval_every,a.batch_size)<=0:p.error('Positive sizes and group>=2 required')
    if a.temperature!=1 or a.top_p!=1:p.error('On-policy updates require untempered, untruncated sampling; top_k is fixed to zero')
    if a.save_every!=a.eval_every:p.error('Save and full validation intervals must coincide')
    if min(a.kl_coef,a.entropy_coef,a.warmup_steps)<0:p.error('Invalid coefficients')
    return a


def main():
    a=parse_args();t0=time.perf_counter();out=fresh_directory(a.out);seed_everything(a.seed);device=pick_device(a.cpu)
    wait_for_memory(device,extra_gib=4)
    dump(out/'config.json',dict(vars(a),training_top_k=0,eval_top_k=50,reserved_free_vram_gib=8))
    dump(out/'environment.json',environment(device))
    dump(out/'provenance.json',dict(model=model_records(a.model),prompts=file_record(a.prompts),val=file_record(a.val),code=code_records()))
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True);tok.pad_token=tok.pad_token or tok.eos_token
    policy=load_any(a.model,dtype=torch.float32,device=device).eval()
    reference=load_any(a.model,dtype=torch.float32,device=device).eval();reference.requires_grad_(False)
    policy.config.use_cache=True
    policy.generation_config.use_cache=True
    for key in ['bos_token_id','eos_token_id','pad_token_id']:setattr(policy.generation_config,key,getattr(tok,key))
    # GenerationConfig defaults to top_k=50; pass top_k=0 explicitly for on-policy rollouts.
    rows=list(read_jsonl(a.prompts));sampler=PromptSampler(rows,a.seed,a.distribution)
    opt=torch.optim.AdamW(policy.parameters(),lr=a.lr,betas=(.9,.95),eps=1e-8,weight_decay=0)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1.,(s+1)/max(1,a.warmup_steps)))
    step=0;seen_responses=seen_tokens=seen_prompts=0;task_exposure=collections.Counter();training_s=validation_s=save_s=0
    checkpoints=[];low_quality_count=0;terminated=None;minimum_observed_free=None
    if device=='cuda':torch.cuda.reset_peak_memory_stats()

    def log(**d):
        d.update(step=step,minutes=(time.perf_counter()-t0)/60,seen_prompts=seen_prompts,seen_responses=seen_responses,seen_response_tokens=seen_tokens)
        with (out/'train_log.jsonl').open('a') as f:f.write(json.dumps(d,allow_nan=False)+'\n')
        print(json.dumps(d,allow_nan=False),flush=True)

    def evaluate(path,tag):
        nonlocal validation_s,low_quality_count
        if device=='cuda':torch.cuda.empty_cache()
        wait_for_memory(device,extra_gib=4)
        dest=out/'validation'/f'{tag}.jsonl'
        cmd=[sys.executable,'-u',str(ROOT/'code/eval_sft.py'),'--model',str(path),'--test',a.val,'--out',str(dest),
             '--template',a.template,'--temperature','0','--n','1','--top-k','50','--max-new-tokens','220',
             '--batch-size',str(a.batch_size),'--seed','0']+(['--cpu'] if a.cpu else [])
        start=time.perf_counter()
        with (out/f'eval_{tag}.log').open('w') as stream:subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True)
        validation_s+=time.perf_counter()-start
        summary=json.loads(dest.with_suffix('.summary.json').read_text())
        overall=summary['overall'];low_quality_count=low_quality_count+1 if min(overall['format_ok'],overall['stopped'])<.5 else 0
        log(event='validation',checkpoint=tag,summary=str(dest.with_suffix('.summary.json')),overall=overall,
            val_pass={t:m['pass_rate'] for t,m in summary['per_task'].items()},fixed_rewards=summary['fixed_rewards'],
            per_task_fixed_rewards=summary['per_task_fixed_rewards'])
        return dict(tag=tag,step=step,model=str(path),summary=str(dest.with_suffix('.summary.json')))

    log(event='start',smoke=a.smoke,params=sum(p.numel() for p in policy.parameters()),training_prompts=len(rows),scheduled_steps=a.steps)
    if a.baseline_summary:
        baseline=json.loads(Path(a.baseline_summary).read_text())
        dump(out/'baseline.json',dict(source=file_record(a.baseline_summary),overall=baseline['overall'],per_task=baseline['per_task']))
        log(event='validation',checkpoint='SFT_step0',summary=a.baseline_summary,overall=baseline['overall'],
            val_pass={t:m['pass_rate'] for t,m in baseline['per_task'].items()},fixed_rewards=baseline['fixed_rewards'])
    else:evaluate(Path(a.model),'SFT_step0')
    try:
        with gzip.open(out/'rollouts.jsonl.gz','wt',encoding='utf-8') as samples:
            while step<a.steps:
                wait_for_memory(device,extra_gib=4)
                batch=sampler.next(a.prompts_per_step);task_exposure.update(x['task'] for x in batch)
                prompts=[x['prompt'] for x in batch];sync(device);start=time.perf_counter()
                responses,stopped,texts,official=generate_group(policy,tok,prompts,a,device)
                sync(device);gen_s=time.perf_counter()-start
                rewards=torch.tensor([REWARDS[a.reward](batch[i//a.group],text,stopped=stopped[i]) for i,text in enumerate(texts)],dtype=torch.float32)
                advantages,group_std=center_rewards(rewards,a.group)
                prompt_tokens=[prompt_ids(tok,p,a.template) for p in prompts for _ in range(a.group)]
                n=len(responses);entropies=[None]*n;kls=[None]*n
                opt.zero_grad(set_to_none=True);sync(device);start=time.perf_counter();totals=dict(pg=0.,kl=0.,entropy=0.)
                # Fixed response order; no microbatch-dependent RNG or unequal tail weighting.
                for start_idx in range(0,n,a.micro_bs):
                    stop=min(n,start_idx+a.micro_bs);pr=prompt_tokens[start_idx:stop];resp=responses[start_idx:stop]
                    wait_for_memory(device,extra_gib=4)
                    with torch.no_grad():ref=response_statistics(reference,pr,resp,tok.pad_token_id,device,need_entropy=False)
                    current=response_statistics(policy,pr,resp,tok.pad_token_id,device,entropy_gradient=a.entropy_coef>0)
                    loss,stats=micro_objective(current,ref,advantages[start_idx:stop].to(device),a.kl_coef,a.entropy_coef,n)
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite policy objective')
                    loss.backward()
                    for key in totals:totals[key]+=float(stats[key].detach())
                    entropies[start_idx:stop]=current['entropy'].detach().cpu().tolist();kls[start_idx:stop]=stats['kl_per_response'].detach().cpu().tolist()
                    del loss,stats,current,ref
                grad=float(torch.nn.utils.clip_grad_norm_(policy.parameters(),1.,error_if_nonfinite=True))
                used_lr=opt.param_groups[0]['lr'];opt.step();sched.step();sync(device);update_s=time.perf_counter()-start
                step+=1;ntok=sum(map(len,responses));seen_prompts+=len(batch);seen_responses+=n;seen_tokens+=ntok;training_s+=gen_s+update_s
                records=[]
                for i,(text,seq,stop) in enumerate(zip(texts,responses,stopped)):
                    ex=batch[i//a.group]
                    record=dict(step=step,id=ex['id'],task=ex['task'],sample=i%a.group,response=text,course_response=official[i],
                                constraints=ex['constraints'],checks=check(ex,text),passed=passed(ex,text),stopped=stop,
                                reward=float(rewards[i]),words=len(text.split()),tokens=len(seq),generated_token_ids=seq,
                                raw_with_special_tokens=tok.decode(seq,skip_special_tokens=False),entropy_nats=entropies[i],kl_sample=kls[i])
                    samples.write(json.dumps(record,ensure_ascii=False)+'\n');records.append(record)
                samples.flush()
                per_task={}
                for task in TASKS:
                    selected=[r for r in records if r['task']==task]
                    groups=[j for j,x in enumerate(batch) if x['task']==task]
                    if not selected:continue
                    per_task[task]=dict(n=len(selected),reward=sum(r['reward'] for r in selected)/len(selected),
                        pass_sample=sum(r['passed'] for r in selected)/len(selected),stopped=sum(r['stopped'] for r in selected)/len(selected),
                        words=sum(r['words'] for r in selected)/len(selected),entropy=sum(r['entropy_nats'] for r in selected)/len(selected),
                        zero_advantage_group_fraction=float((group_std[groups]<1e-8).float().mean()))
                memory=wait_for_memory(device)
                if memory:minimum_observed_free=min(minimum_observed_free or memory['free_bytes'],memory['free_bytes'])
                log(event='train',reward=float(rewards.mean()),pass_sample=sum(r['passed'] for r in records)/n,
                    format_ok=sum(r['checks']['format_ok'] for r in records)/n,stopped=sum(stopped)/n,words=sum(r['words'] for r in records)/n,
                    response_tokens=ntok,token_limit_fraction=sum(len(r)==a.max_new_tokens and not s for r,s in zip(responses,stopped))/n,
                    entropy=totals['entropy'],kl=totals['kl'],pg_loss=totals['pg'],gnorm=grad,lr=used_lr,next_lr=sched.get_last_lr()[0],
                    reward_std_zero_groups=int((group_std<1e-8).sum()),zero_advantage_group_fraction=float((group_std<1e-8).float().mean()),
                    per_task=per_task,prompt_ids=[r['id'] for r in batch],generation_seconds=gen_s,update_seconds=update_s,
                    gen_tok_per_s=ntok/max(gen_s,1e-9),vram=memory)
                if step%a.save_every==0 or step==a.steps:
                    tag='final' if step==a.steps else f'step{step}';path=out/tag;start=time.perf_counter()
                    save_checkpoint(policy,tok,path);save_s+=time.perf_counter()-start
                    ck=evaluate(path,tag);checkpoints.append(ck)
                    dump(out/'checkpoints.json',checkpoints)
                    if low_quality_count>=2:
                        terminated='format_or_stop_below_50pct_at_two_consecutive_validations';break
        if terminated:
            dump(out/'failure.json',dict(reason=terminated,actual_steps=step,scheduled_steps=a.steps,checkpoints=checkpoints))
        metrics=dict(done=not bool(terminated),terminated_reason=terminated,smoke=a.smoke,steps=step,scheduled_steps=a.steps,
                     seen_prompts=seen_prompts,seen_responses=seen_responses,seen_response_tokens=seen_tokens,training_seconds=training_s,
                     validation_seconds=validation_s,save_seconds=save_s,total_seconds=time.perf_counter()-t0,
                     peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
                     peak_reserved_bytes=torch.cuda.max_memory_reserved() if device=='cuda' else None,
                     minimum_observed_driver_free_bytes=minimum_observed_free,task_prompt_exposure=dict(task_exposure),checkpoints=checkpoints)
        dump(out/'metrics.json',metrics);log(event='done',**metrics)
    except Exception as e:
        dump(out/'failure.json',dict(error=repr(e),actual_steps=step,scheduled_steps=a.steps,checkpoints=checkpoints));raise


if __name__=='__main__':main()
