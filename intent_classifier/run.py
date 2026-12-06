#!/usr/bin/env python3
"""Exploratory intent routing baseline; outputs predictions, not gold labels."""
import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / 'results'

RULES = {
    'modify_graph': r'\b(add|create|remove|delete|connect|disconnect|modify|update)\b.{0,80}\b(node|edge|graph|pipeline|workflow)\b',
    'analyze_graph': r'\b(graph|nodes?|edges?|vertices|vertex|neighbou?rs?|parent nodes?|shortest path|breadth.first|bfs|connectivity)\b',
    'run_computation': r'\b(run|execute|train|fit|evaluate)\b.{0,70}\b(model|pipeline|workflow|experiment|training)\b',
    'configure_model': r'\b(set|change|update|adjust|tune|configure)\b.{0,70}\b(parameter|hyperparameter|learning rate|model)\b',
    'find_information': r'\b(find|search|look for|locate|retrieve|show me|list|which|what|who|where)\b',
    'calculate_analyze': r'\b(calculate|compute|compare|analy[sz]e|average|sum|total|factorial|area|statistics)\b',
    'plan_workflow': r'\b(plan|steps|workflow|sequence|how to)\b',
    'perform_action': r'\b(send|book|order|buy|open|write|save|download|upload|install|create|delete|update)\b',
}
PATTERNS = [(name, re.compile(pattern, re.I | re.S)) for name, pattern in RULES.items()]

def predict(text):
    matched = [name for name, pattern in PATTERNS if pattern.search(text)]
    return matched or ['unknown']

def messages(obj):
    if isinstance(obj, dict):
        if obj.get('role') == 'user' and isinstance(obj.get('content'), str):
            yield obj['content']
        else:
            for value in obj.values():
                yield from messages(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from messages(value)

def records():
    data = ROOT / 'benchmarks/BFCL/upstream/bfcl_eval/data'
    for path in sorted(data.glob('BFCL_v4_*.json')):
        if path.name == 'BFCL_v4_format_sensitivity.json':
            continue  # IDs referencing existing questions, not separate prompts.
        with path.open(encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                for n, text in enumerate(messages(item.get('question', []))):
                    yield 'BFCL', path.name, str(item.get('id', '')) + ':' + str(n), text
    path = ROOT / 'benchmarks/STaRK-MAG/data/qa/mag/stark_qa/stark_qa.csv'
    with path.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            yield 'STaRK-MAG', path.name, row['id'], row['query']
    for path in sorted((ROOT / 'benchmarks/WorFBench/upstream/gold_traj').glob('*/graph_eval.json')):
        with path.open(encoding='utf-8') as f:
            items = json.load(f)
        for i, item in enumerate(items):
            for n, text in enumerate(messages(item.get('conversations', []))):
                # Tool descriptions are context, not part of the user request.
                text = re.split(r'\n(?:The api list|The action list|The tool list|Available tools)', text, maxsplit=1, flags=re.I)[0]
                yield 'WorFBench', path.parent.name, f'{i}:{n}', text
    try:
        import pandas as pd
        for path in sorted((ROOT / 'benchmarks/GraphWalks/upstream').glob('*.parquet')):
            df = pd.read_parquet(path, columns=['prompt'])
            for i, text in enumerate(df['prompt']):
                yield 'GraphWalks', path.name, str(i), str(text)
    except (ImportError, ModuleNotFoundError) as exc:
        print(f'GraphWalks skipped: parquet reader unavailable ({exc})')
    print('GABench skipped: no generated question dataset present.')

def main():
    OUT.mkdir(exist_ok=True)
    counts = Counter()
    with (OUT / 'predictions.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['benchmark', 'source', 'id', 'request', 'predicted_intents', 'gold_intents'])
        for bench, source, ident, text in records():
            labels = predict(text)
            writer.writerow([bench, source, ident, text, '|'.join(labels), ''])
            counts[(bench, 'requests')] += 1
            for label in labels:
                counts[(bench, label)] += 1
    with (OUT / 'counts.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['benchmark', 'metric', 'count'])
        for (bench, metric), count in sorted(counts.items()):
            writer.writerow([bench, metric, count])
    for (bench, metric), count in sorted(counts.items()):
        print(f'{bench}: {metric} = {count}')

if __name__ == '__main__':
    main()
