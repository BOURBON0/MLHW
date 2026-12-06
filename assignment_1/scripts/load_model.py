"""Load the delivered HF model and generate; no training or network download required."""
import argparse
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
p=argparse.ArgumentParser();p.add_argument('--model',default=str(Path(__file__).resolve().parents[1]/'runs/B3_long_s42/final'));p.add_argument('--cpu',action='store_true');p.add_argument('--prompt',default='Once upon a time, a small fox found a blue key.');p.add_argument('--max-new-tokens',type=int,default=60);a=p.parse_args()
device='cuda' if torch.cuda.is_available() and not a.cpu else 'cpu';torch.set_num_threads(4)
tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True);m=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.bfloat16,local_files_only=True).to(device).eval();ids=tok(a.prompt,return_tensors='pt').to(device)
with torch.no_grad():out=m.generate(**ids,max_new_tokens=a.max_new_tokens,do_sample=False,pad_token_id=tok.pad_token_id)
print(tok.decode(out[0],skip_special_tokens=True))
