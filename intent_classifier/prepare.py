#!/usr/bin/env python3
"""Extract benchmark user requests into JSONL for intent annotation and evaluation."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def user_messages(obj):
    if isinstance(obj, dict):
        if obj.get('role') == 'user' and isinstance(obj.get('content'), str):
            yield obj['content']
        else:
            for value in obj.values():
                yield from user_messages(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from user_messages(value)

def make(benchmark, source, item_id, request):
    return {'benchmark': benchmark, 'source': source, 'id': str(item_id),
            'request': request, 'gold_intents': None}

def extract():
    found = set()
    bfcl = ROOT / 'benchmarks/BFCL/upstream/bfcl_eval/data'
    for path in sorted(bfcl.glob('BFCL_v4_*.json')):
        if path.name == 'BFCL_v4_format_sensitivity.json':
            continue
        found.add('BFCL')
        with path.open(encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                # Preserve all user turns in one task, avoiding leakage from tool docs.
                turns = list(user_messages(item.get('question', [])))
                if turns:
                    yield make('BFCL', path.name, item['id'], '\n'.join(f'User turn {i+1}: {s}' for i, s in enumerate(turns)))
    stark = ROOT / 'benchmarks/STaRK-MAG/data/qa/mag/stark_qa/stark_qa.csv'
    if stark.exists():
        found.add('STaRK-MAG')
        with stark.open(encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                yield make('STaRK-MAG', stark.name, row['id'], row['query'])
    for path in sorted((ROOT / 'benchmarks/WorFBench/upstream/gold_traj').glob('*/graph_eval.json')):
        found.add('WorFBench')
        with path.open(encoding='utf-8') as f:
            for i, item in enumerate(json.load(f)):
                turns = list(user_messages(item.get('conversations', [])))
                for n, text in enumerate(turns):
                    # Remove known tool-list sections; some other templates retain context.
                    text = re.split(r'\n(?:The api list|The action list|The tool list|Available tools)', text, maxsplit=1, flags=re.I)[0]
                    yield make('WorFBench', path.parent.name, f'{i}:{n}', text)
    paths = sorted((ROOT / 'benchmarks/GraphWalks/upstream').glob('*.parquet'))
    if paths:
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError('GraphWalks requires pyarrow; install requirements.txt') from exc
        for path in paths:
            found.add('GraphWalks')
            row_number = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=['prompt']):
                for prompt in batch.column(0).to_pylist():
                    yield make('GraphWalks', path.name, row_number, prompt)
                    row_number += 1
    missing = {'BFCL', 'STaRK-MAG', 'WorFBench', 'GraphWalks'} - found
    for name in sorted(missing):
        print(f'WARNING: no data found for {name}', file=sys.stderr)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=ROOT / 'intent_classifier/data/requests.jsonl')
    ap.add_argument('--gabench-jsonl', type=Path, help='Prepared GABench JSONL: id, request and optional source per line')
    args = ap.parse_args()
    if not args.gabench_jsonl:
        print('WARNING: GABench needs generated questions; use --gabench-jsonl.', file=sys.stderr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with args.output.open('w', encoding='utf-8') as output:
        for row in extract():
            output.write(json.dumps(row, ensure_ascii=False) + '\n')
            counts[row['benchmark']] = counts.get(row['benchmark'], 0) + 1
        if args.gabench_jsonl:
            with args.gabench_jsonl.open(encoding='utf-8') as f:
                for line in f:
                    item = json.loads(line)
                    if not isinstance(item.get('request'), str) or not item.get('id') and item.get('id') != 0:
                        raise ValueError('GABench JSONL: each line needs id and request')
                    row = make('GABench', item.get('source', args.gabench_jsonl.name), item['id'], item['request'])
                    output.write(json.dumps(row, ensure_ascii=False) + '\n')
                    counts['GABench'] = counts.get('GABench', 0) + 1
    print(f'Wrote {args.output}: {counts}')

if __name__ == '__main__':
    main()
