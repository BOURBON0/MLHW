"""Respect the user's 8 GiB driver-free VRAM floor at safe allocation boundaries."""
import json
import time
import torch

GIB=1024**3


def wait_for_memory(device='cuda', extra_gib=0.0):
    if str(device).split(':')[0]!='cuda':return None
    required=int((8.0+extra_gib)*GIB)
    while True:
        free,total=torch.cuda.mem_get_info()
        if free>=required:return dict(free_bytes=free,total_bytes=total,required_free_bytes=required)
        torch.cuda.empty_cache()
        free,total=torch.cuda.mem_get_info()
        if free>=required:return dict(free_bytes=free,total_bytes=total,required_free_bytes=required)
        print(json.dumps(dict(event='waiting_for_vram',free_gib=round(free/GIB,3),required_gib=8+extra_gib,
                              reserve_gib=8,poll_seconds=10)),flush=True)
        time.sleep(10)
