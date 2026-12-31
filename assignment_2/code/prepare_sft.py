"""Read-only course-data audit, training-side quarantine, and full pretrain scan.

8-gram candidate engine is reused from Assignment 1; full text confirms matches.
Neither official validation nor test data are rewritten. Test responses are used
only for contamination audit, never as model inputs or model-selection signals.
"""
import collections
import itertools
import json
import os
import re
import subprocess
import time
import unicodedata
from pathlib import Path

os.environ.setdefault('RAYON_NUM_THREADS', '8')
import numpy as np
from transformers import AutoTokenizer
from chat import read_jsonl
from tasks import TASKS, check, make_prompt, sentences, words
from experiment_utils import ROOT, dump, file_record, model_records, sha256

PREP = ROOT / 'results/preparation'
A1 = ROOT.parent / 'assignment_1'


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split())


def variants(ex):
    result = {'response': ex['response']}
    if ex['task'] == 'continue':
        prefix = ex['constraints']['prefix']
        if not norm(ex['response']).casefold().startswith(norm(prefix).casefold()):
            result['restored_story'] = prefix.rstrip() + ' ' + ex['response'].lstrip()
    return result


def grams(text):
    w = re.findall(r'[a-z0-9_]+', text.lower(), flags=re.ASCII)
    return set(zip(*(w[i:] for i in range(8))))


def quantiles(values):
    return dict(zip(['min', 'p25', 'p50', 'p75', 'p95', 'p99', 'max'],
                    np.quantile(values, [0, .25, .5, .75, .95, .99, 1]).tolist()))


def jsonl(path, rows):
    with Path(path).open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def scan(name, refs, sources):
    """sources yields stable source IDs and text; full-text verification second pass."""
    target = PREP / f'{name}_candidates.tsv'
    exact_index = collections.defaultdict(list)
    for ident, text in refs.items():
        exact_index[norm(text)].append(ident)
    exact = []
    start = time.perf_counter()
    count = 0
    with target.open('w') as output, (PREP / f'{name}_scan.log').open('w') as err:
        proc = subprocess.Popen([str(PREP / 'ngram_scan')], stdin=subprocess.PIPE,
                                stdout=output, stderr=err, text=True)
        try:
            for ident, text in refs.items():
                proc.stdin.write('E\t' + ident + '\t' + ' '.join(text.split()) + '\n')
            for ident, text in sources():
                count += 1
                for ref in exact_index.get(norm(text), []):
                    exact.append(dict(source=ident, reference=ref))
                proc.stdin.write('T\t' + ident + '\t' + ' '.join(text.split()) + '\n')
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError(f'{name} scanner failed')
        except BaseException:
            proc.kill()
            proc.wait()
            raise
    possible = collections.defaultdict(list)
    candidate_pairs = moderate = 0
    for line in target.open():
        a, b, n, e, t = line.rstrip().split('\t')
        n, e, t = int(n), int(e), int(t)
        candidate_pairs += 1
        moderate += n / max(e, 1) >= .5
        if n / max(e, 1) >= .8:
            possible[a].append(b)
    verified = []
    ref_grams = {}
    for ident, text in sources():
        if ident not in possible:
            continue
        g = grams(text)
        for ref in possible[ident]:
            if ref not in ref_grams:
                ref_grams[ref] = grams(refs[ref])
            eg = ref_grams[ref]
            shared = len(g & eg)
            if shared >= 20 and shared / max(1, len(eg)) >= .8:
                verified.append(dict(source=ident, reference=ref, shared_8grams=shared,
                                     reference_8grams=len(eg), source_8grams=len(g),
                                     reference_coverage=shared / len(eg),
                                     source_excerpt=text[:400], reference_excerpt=refs[ref][:400]))
    report = dict(source_text_variants=count, reference_text_variants=len(refs),
                  candidate_pairs_20plus=candidate_pairs, candidate_pairs_50pct=moderate,
                  confirmed_high_coverage_pairs=len(verified), exact_pairs=exact, verified=verified,
                  seconds=time.perf_counter() - start,
                  rule='ASCII lowercase alphanumeric/underscore unique 8-grams; >=20 shared and >=80% reference coverage, confirmed in text')
    dump(PREP / f'{name}.json', report)
    print(name, {k: v for k, v in report.items() if k not in ['exact_pairs', 'verified']}, flush=True)
    return report


def main():
    PREP.mkdir(parents=True, exist_ok=True)
    if (PREP / 'data_audit.json').exists():
        raise FileExistsError('Audit already exists; archive it explicitly before recomputing')
    subprocess.run(['g++', '-O3', '-std=c++17', str(A1 / 'code/ngram_scan.cpp'),
                    '-o', str(PREP / 'ngram_scan')], check=True)
    tok = AutoTokenizer.from_pretrained(A1 / 'runs/B3_long_s42/final', local_files_only=True)
    datasets, report, text_sets = {}, {}, {}
    for split in ['train', 'val', 'test']:
        rows = list(read_jsonl(str(ROOT / f'data/sft_{split}.jsonl.xz')))
        datasets[split] = rows
        ids, suffixes, texts = set(), set(), set()
        counts, failures = collections.Counter(), collections.Counter()
        task_lengths, task_words, task_sentences = [collections.defaultdict(list) for _ in range(3)]
        prompt_mismatches = []
        max_prompt = 0
        for start in range(0, len(rows), 1000):
            batch = rows[start:start + 1000]
            ps = tok(['Question: ' + x['prompt'] + '\nAnswer:' for x in batch], add_special_tokens=False)['input_ids']
            rs = tok([' ' + x['response'].strip() for x in batch], add_special_tokens=False)['input_ids']
            for x, p, r in zip(batch, ps, rs):
                assert all(k in x for k in ['id', 'task', 'constraints', 'prompt', 'response'])
                assert x['task'] in TASKS and x['prompt'].strip() and x['response'].strip()
                assert x['id'] not in ids
                ids.add(x['id'])
                suffixes.add(x['id'].rsplit('_', 1)[-1])
                for text in variants(x).values():
                    texts.add(norm(text))
                counts[x['task']] += 1
                if make_prompt(x) != x['prompt']:
                    prompt_mismatches.append(x['id'])
                for key, passed in check(x, x['response']).items():
                    if not passed:
                        failures[x['task'] + '/' + key.split(':')[0]] += 1
                task_lengths[x['task']].append(len(p) + len(r) + 2)
                task_words[x['task']].append(len(words(x['response'])))
                task_sentences[x['task']].append(len(sentences(x['response'])))
                max_prompt = max(max_prompt, len(p) + 1)
        text_sets[split] = dict(ids=ids, suffixes=suffixes, text_variants=texts)
        report[split] = dict(source=file_record(ROOT / f'data/sft_{split}.jsonl.xz'), count=len(rows),
                             tasks=dict(counts), prompt_mismatches=prompt_mismatches,
                             reference_check_failures=dict(failures), unique_ids=len(ids),
                             unique_suffixes=len(suffixes), unique_text_variants=len(texts),
                             max_prompt_tokens=max_prompt,
                             per_task={task:dict(tokens=quantiles(task_lengths[task]),
                                                 over512=sum(n > 512 for n in task_lengths[task]),
                                                 words=quantiles(task_words[task]), sentences=quantiles(task_sentences[task]))
                                       for task in TASKS})
        print('AUDITED', split, len(rows), 'failures', dict(failures), flush=True)
    overlaps = {}
    for a, b in itertools.combinations(datasets, 2):
        overlaps[f'{a}/{b}'] = {k:len(text_sets[a][k] & text_sets[b][k]) for k in text_sets[a]}
    # Responses and restored continuation stories are both indexed.
    refs = {f'{split}/{x["id"]}/{kind}': text for split in ['val', 'test']
            for x in datasets[split] for kind, text in variants(x).items()}
    def train_sources():
        for x in datasets['train']:
            for kind, text in variants(x).items():
                yield f'train/{x["id"]}/{kind}', text
    cross = scan('sft_cross_split', refs, train_sources)
    val_refs = {k: v for k, v in refs.items() if k.startswith('test/')}
    def val_sources():
        yield from ((k, v) for k, v in refs.items() if k.startswith('val/'))
    holdout = scan('val_test_overlap', val_refs, val_sources)
    bad_ids = {r['source'].split('/')[1] for r in cross['verified'] + cross['exact_pairs']}
    effective = [x for x in datasets['train'] if x['id'] not in bad_ids]
    quarantine = [x for x in datasets['train'] if x['id'] in bad_ids]
    jsonl(PREP / 'quarantine_train.jsonl', quarantine)
    if bad_ids:
        effective_path = ROOT / 'data/derived/sft_train_clean.jsonl'
        effective_path.parent.mkdir(exist_ok=True)
        jsonl(effective_path, effective)
    else:
        effective_path = ROOT / 'data/sft_train.jsonl.xz'
    # All six actual B3 training domains, not only the TinyStories source.
    pretrain_paths = sorted((A1 / 'processed/train').glob('*.jsonl'))
    assert len(pretrain_paths) == 6
    def pretrain_sources():
        for path in pretrain_paths:
            print('PRETRAIN PASS', path.stem, flush=True)
            with path.open() as stream:
                for i, line in enumerate(stream):
                    yield f'{path.stem}/{i}', json.loads(line)['text']
    contamination = scan('pretrain_holdout', refs, pretrain_sources)
    provenance = json.loads((A1 / 'processed/manifests/audit.json').read_text())
    files = {}
    for p in pretrain_paths:
        rec = file_record(p)
        rec['matches_a1_audit'] = rec['sha256'] == provenance[p.stem]['train_sha256']
        assert rec['matches_a1_audit'], p
        files[p.stem] = rec
    final = dict(splits=report, cross_split_exact=overlaps, normalization='NFKC + whitespace collapse',
                 effective_train=file_record(effective_path), effective_train_count=len(effective),
                 effective_train_tasks=dict(collections.Counter(x['task'] for x in effective)),
                 removed_train_ids=sorted(bad_ids), steps_per_epoch_batch64=int(np.ceil(len(effective)/64)),
                 tokenizer=dict(bos=tok.bos_token_id, eos=tok.eos_token_id, pad=tok.pad_token_id,
                                has_chat_template=bool(tok.chat_template)),
                 pretrain_sources=files, bases={name:model_records(A1 / f'runs/{name}_long_s42/final') for name in ['B3','B1'] if (A1 / f'runs/{name}_long_s42/final').is_dir()},
                 sft_near_duplicate_pairs=cross['confirmed_high_coverage_pairs'],
                 val_test_near_duplicate_pairs=holdout['confirmed_high_coverage_pairs'],
                 pretrain_holdout_exact_pairs=len(contamination['exact_pairs']),
                 pretrain_holdout_near_pairs=contamination['confirmed_high_coverage_pairs'],
                 limitation='Threshold audit is not a proof of semantic non-overlap. Pretrain weights cannot be decontaminated retroactively.',
                 no_model_training=True)
    dump(PREP / 'data_audit.json', final)
    print('AUDIT_COMPLETE', 'effective train', len(effective), 'removed', len(bad_ids), flush=True)


if __name__ == '__main__':
    main()
