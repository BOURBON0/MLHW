"""RL audit of IDs, fields and available text; no training or decoding."""
import collections
import json
import random
import re
import subprocess
import unicodedata
from pathlib import Path

from transformers import AutoTokenizer
from chat import read_jsonl, prompt_ids
from tasks import TASKS, make_prompt
from experiment_utils import ROOT, dump, file_record, model_records, sha256


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC',text).split())


def grams(text):
    words=re.findall(r'[a-z0-9_]+',text.lower(),flags=re.ASCII)
    return set(zip(*(words[i:] for i in range(8))))


def write_rows(path,rows):
    with path.open('w') as f:
        for x in rows:f.write(json.dumps(x,ensure_ascii=False)+'\n')


def main():
    p=ROOT/'work/preparation';p.mkdir(parents=True,exist_ok=True)
    if (p/'data_audit.json').exists():raise FileExistsError('Audit exists')
    base=ROOT.parent/'assignment_2/checkpoints/SFT_B3'
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    data={s:list(read_jsonl(str((ROOT/'data/rl_train.jsonl.xz' if s=='rl_train' else ROOT.parent/f'assignment_2/data/{s}.jsonl.xz')))) for s in ['rl_train','sft_val','sft_test']}
    rl=data['rl_train'];assert len(rl)==10000 and not any('response' in x for x in rl)
    assert len({x['id'] for x in rl})==10000
    assert dict(collections.Counter(x['task'] for x in rl))=={t:4000 if t=='combo' else 1000 for t in TASKS}
    stats={}
    for s,rows in data.items():
        assert all(x['task'] in TASKS and x['prompt'].strip() and make_prompt(x)==x['prompt'] for x in rows)
        lengths=[len(prompt_ids(tok,x['prompt'])) for x in rows]
        assert max(lengths)+220<=1024
        stats[s]=dict(file=file_record((ROOT/'data/rl_train.jsonl.xz' if s=='rl_train' else ROOT.parent/f'assignment_2/data/{s}.jsonl.xz')),count=len(rows),tasks=dict(collections.Counter(x['task'] for x in rows)),
                      prompt_token_max=max(lengths),prompt_token_mean=sum(lengths)/len(lengths),unique_ids=len({x['id'] for x in rows}))
    overlap={};rl_ids={x['id'] for x in rl};suffix={x.rsplit('_',1)[-1] for x in rl_ids}
    prompt_set={norm(x['prompt']) for x in rl}
    for s in ['train','val','test']:
        full_ids=set();tails=set();prompts=set()
        for x in read_jsonl(str(ROOT.parent/f'assignment_2/data/sft_{s}.jsonl.xz')):
            full_ids.add(x['id']);tails.add(x['id'].rsplit('_',1)[-1]);prompts.add(norm(x['prompt']))
        overlap[s]=dict(full_id=len(rl_ids&full_ids),id_suffix=len(suffix&tails),unique_shared_prompts=len(prompt_set&prompts))
        assert not overlap[s]['full_id'] and not overlap[s]['id_suffix']
    subprocess.run(['g++','-O3','-std=c++17',str(ROOT.parent/'assignment_1/code/ngram_scan.cpp'),'-o',str(p/'ngram_scan')],check=True)
    refs={x['id']:x['constraints']['prefix'] for x in rl if x['task']=='continue'}
    def sources():
        for split in ['train','val','test']:
            for x in read_jsonl(str(ROOT.parent/f'assignment_2/data/sft_{split}.jsonl.xz')):
                yield f'{split}/{x["id"]}/answer',x['response']
                if x['task']=='continue':
                    prefix=x['constraints']['prefix']
                    if not norm(x['response']).casefold().startswith(norm(prefix).casefold()):
                        yield f'{split}/{x["id"]}/restored',prefix+' '+x['response']
    with (p/'prefix_candidates.tsv').open('w') as out,(p/'prefix_scan.log').open('w') as err:
        proc=subprocess.Popen([str(p/'ngram_scan')],stdin=subprocess.PIPE,stdout=out,stderr=err,text=True)
        for ident,text in refs.items():proc.stdin.write('E\t'+ident+'\t'+' '.join(text.split())+'\n')
        for ident,text in sources():proc.stdin.write('T\t'+ident+'\t'+' '.join(text.split())+'\n')
        proc.stdin.close();assert proc.wait()==0
    candidates=collections.defaultdict(list);total_pairs=0
    for line in (p/'prefix_candidates.tsv').open():
        source,ref,n,ng,nt=line.rstrip().split('\t');total_pairs+=1
        if int(n)/max(1,int(ng))>=.8:candidates[source].append(ref)
    verified=[];refgrams={k:grams(t) for k,t in refs.items()}
    for ident,text in sources():
        if ident not in candidates:continue
        sg=grams(text)
        for ref in candidates[ident]:
            rg=refgrams[ref];n=len(sg&rg)
            if n>=20 and n/max(1,len(rg))>=.8:
                verified.append(dict(sft_source=ident,rl_id=ref,shared=n,prefix_grams=len(rg),coverage=n/len(rg),
                  exact_prefix_substring=norm(refs[ref]) in norm(text),rl_prefix=refs[ref],sft_excerpt=text[:600]))
    write_rows(p/'prefix_evidence.jsonl',verified)
    rng=random.Random(42);probe=[];smoke=[];inspection=[]
    for task in TASKS:
        members=sorted([x for x in rl if x['task']==task],key=lambda x:x['id'])
        probe+=rng.sample(members,64);smoke+=members[:4]
        tests=sorted(x['id'] for x in data['sft_test'] if x['task']==task)
        inspection+=rng.sample(tests,10)
    write_rows(p/'reward_probe_prompts.jsonl',probe);write_rows(p/'smoke_prompts.jsonl',smoke)
    dump(p/'inspection_ids.json',dict(ids=inspection,seed=42,per_task=10,purpose='Fixed before any RL generation'))
    report=dict(splits=stats,id_overlap=overlap,prefix_reference_count=len(refs),
                shared_20gram_pairs=total_pairs,verified_high_coverage_prefix_pairs=len(verified),
                exact_prefix_substring_pairs=sum(x['exact_prefix_substring'] for x in verified),
                retained_prompts=10000,excluded_ids=[],effective_prompts=file_record(ROOT/'data/rl_train.jsonl.xz'),
                base=model_records(base),source_story_identity='No shared supplied identifiers. Full stories unavailable for RL; shared prefixes and common generic prompts are not proof of identical source stories.',
                audit_limitation='8-gram checks cover the 1000 available continuation prefixes only. The other RL tasks lack source-story text; semantic/full-story non-overlap cannot be certified.',
                prefix_rule='>=20 actual ASCII lowercase word 8-grams and >=80% RL-prefix coverage; recorded as partial-text evidence, not automatically excluded',
                no_test_response_used_for_training=True)
    dump(p/'data_audit.json',report)
    print('AUDIT_COMPLETE',stats['rl_train'], 'prefix evidence',len(verified),flush=True)


if __name__=='__main__':main()
