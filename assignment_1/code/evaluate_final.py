"""Final evaluation after frozen selection and completed long training."""
import json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME',str(ROOT.parent/'hf_cache'));os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('HF_DATASETS_OFFLINE','1')
def main():
 selected=json.loads((ROOT/'results/selection/decision.json').read_text())['selected']
 models=[ROOT/'checkpoints/M1',ROOT/'runs/B1_long_s42/final',ROOT/f'runs/{selected}_long_s42/final']
 for m in models:assert (m/'model.safetensors').is_file(),m
 out=ROOT/'results/final_eval';out.mkdir(parents=True,exist_ok=True)
 subprocess.run([sys.executable,str(ROOT/'code/evaluate.py'),'--models',*map(str,models),'--vals-dir',str(ROOT/'data/heldout'),'--seq-len','512','--dtype','bf16','--lmeval','--arithmetic','--out',str(out/'metrics.json')],check=True)
 import torch
 from transformers import AutoTokenizer
 sys.path.insert(0,str(ROOT/'code'));from model import load_any
 cfg=json.loads((ROOT/'configs/prefixes.json').read_text());dest=ROOT/'results/generations';dest.mkdir(exist_ok=True)
 for m in models:
  tok=AutoTokenizer.from_pretrained(m,local_files_only=True);model=load_any(str(m),dtype=torch.bfloat16,device='cuda').eval()
  with (dest/(m.parent.name+'_samples.jsonl')).open('w') as f:
   for domain,prefixes in cfg['prefixes'].items():
    for i,prefix in enumerate(prefixes):
     for mode in ['greedy','sample']:
      torch.manual_seed(cfg['seed']);ids=tok(prefix,return_tensors='pt').input_ids.cuda()
      with torch.no_grad():output=model.generate(ids,max_new_tokens=cfg['max_new_tokens'],do_sample=mode=='sample',pad_token_id=tok.pad_token_id,**(cfg['sampling'] if mode=='sample' else {}))
      f.write(json.dumps(dict(domain=domain,prefix_id=i,prefix=prefix,mode=mode,model=str(m),seed=cfg['seed'],text=tok.decode(output[0,ids.shape[1]:],skip_special_tokens=True)))+'\n')
  del model;torch.cuda.empty_cache()
if __name__=='__main__':main()
