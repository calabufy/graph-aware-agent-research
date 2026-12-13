#!/usr/bin/env python3
"""Score predictions against independent, human-annotated JSONL labels."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from masfactory_run import LABELS, normalize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gold', type=Path, required=True, help='JSONL with benchmark, source, id, gold_intents')
    p.add_argument('--predictions', type=Path, required=True)
    a = p.parse_args()
    gold = {}
    with a.gold.open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            if row.get('gold_intents') is not None:
                key = (row['benchmark'], row['source'], str(row['id']))
                if key in gold:
                    raise ValueError(f'duplicate gold key: {key}')
                request_hash = hashlib.sha256(row['request'].encode()).hexdigest() if isinstance(row.get('request'), str) else None
                gold[key] = (set(normalize(row['gold_intents'])), request_hash)
    if not gold:
        raise ValueError('No independently annotated gold_intents found')
    stats = {}
    with a.predictions.open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            if row['status'] != 'ok':
                continue
            key = (row['benchmark'], row['source'], str(row['id']))
            if key not in gold:
                continue
            group = (row['model'], row['benchmark'])
            if group not in stats:
                stats[group] = {'n': 0, 'exact': 0, 'tp': Counter(), 'fp': Counter(), 'fn': Counter(), 'seen': set()}
            s = stats[group]
            if key in s['seen']:
                raise ValueError(f'duplicate successful prediction for {group} {key}; select one run')
            s['seen'].add(key)
            pred = set(normalize(row['intents']))
            actual, expected_hash = gold[key]
            if expected_hash is not None and row.get('request_hash') != expected_hash:
                raise ValueError(f'request has changed since annotation: {key}')
            s['n'] += 1
            s['exact'] += pred == actual
            s['tp'].update(pred & actual)
            s['fp'].update(pred - actual)
            s['fn'].update(actual - pred)
    for (model, bench), s in sorted(stats.items()):
        print(f"\n{model} / {bench}: n={s['n']} exact_match={s['exact']/s['n']:.3f}")
        for label in LABELS:
            tp, fp, fn = s['tp'][label], s['fp'][label], s['fn'][label]
            precision = tp / (tp + fp) if tp + fp else 0
            recall = tp / (tp + fn) if tp + fn else 0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
            print(f'  {label}: P={precision:.3f} R={recall:.3f} F1={f1:.3f} support={tp+fn}')
    if not stats:
        print('No successful predictions matched the annotated sample.')

if __name__ == '__main__':
    main()
