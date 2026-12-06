"""Plot recorded training metrics, without fabricating missing results."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('runs',nargs='+');p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
for metric in ['train_ce','train_loss','val_loss','grad_norm','lr','tok_per_s_train']:
 fig,ax=plt.subplots()
 for r in a.runs:
  records=[json.loads(x) for x in (Path(r)/'train_log.jsonl').read_text().splitlines()];rows=[x for x in records if metric in x]
  if rows:ax.plot([x['tokens'] for x in rows],[x[metric] for x in rows],label=Path(r).name)
 ax.set(xlabel='Consumed tokens',ylabel=metric);ax.legend();fig.tight_layout();fig.savefig(out/f'{metric}.png');plt.close(fig)
all_records={r:[json.loads(x) for x in (Path(r)/'train_log.jsonl').read_text().splitlines()] for r in a.runs}
domains=sorted({d for records in all_records.values() for rec in records for d in rec.get('vals',{})})
for domain in domains:
 fig,ax=plt.subplots()
 for r,records in all_records.items():
  rows=[x for x in records if domain in x.get('vals',{})]
  if rows:ax.plot([x['tokens'] for x in rows],[x['vals'][domain]['bpc'] for x in rows],label=Path(r).name)
 ax.set(xlabel='Consumed tokens',ylabel='BPC (training context length)',title=domain);ax.legend();fig.tight_layout();fig.savefig(out/f'bpc_{domain}.png');plt.close(fig)
