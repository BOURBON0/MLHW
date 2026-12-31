"""Train the two RL seeds sequentially and evaluate their actual endpoints."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(script, **config):
    cmd = [sys.executable, str(ROOT / 'code' / script)]
    for key, value in config.items():
        flag = '--' + key.replace('_', '-')
        if isinstance(value, bool):
            if value:
                cmd.append(flag)
        else:
            cmd.extend([flag, str(value)])
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    protocol = json.loads((ROOT / 'configs/protocol.json').read_text())
    settings = protocol['evaluation']
    test = '../assignment_2/data/sft_test.jsonl.xz'
    configs = [json.loads((ROOT / item['config']).read_text()) for item in protocol['runs']]
    for config in configs:
        for path in [config['model'], config['prompts'], config['val'], test]:
            if not (ROOT / path).exists():
                parser.error(f'Missing input {path}')
        if (ROOT / config['out']).exists():
            parser.error(f"Output already exists: {config['out']}")

    def evaluate(name, path):
        for mode in ['greedy', 'sample']:
            sampled = mode == 'sample'
            run('eval_sft.py', model=path, test=test, out=f'work/test/{name}_{mode}.jsonl',
                temperature=settings['temperature_sample'] if sampled else 0,
                n=settings['samples_per_prompt'] if sampled else 1, top_p=settings['top_p'],
                top_k=protocol['eval_top_k'], max_new_tokens=settings['max_new_tokens'],
                batch_size=settings['batch_size'], seed=settings['seed'], cpu=args.cpu)

    evaluate('SFT', configs[0]['model'])
    for config in configs:
        config['cpu'] = args.cpu
        run('rl.py', **config)
        folder = ROOT / config['out']
        metrics = json.loads((folder / 'metrics.json').read_text())
        endpoint = metrics['checkpoints'][-1]['tag']
        evaluate(f"seed{config['seed']}_{endpoint}", folder / endpoint)


if __name__ == '__main__':
    main()
