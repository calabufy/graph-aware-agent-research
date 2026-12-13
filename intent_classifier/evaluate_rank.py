"""Evaluate execution order on gold candidate sets. Count missing/invalid outputs as failures."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
from masfactory_run import normalize


def score(gold, predicted):
    if not predicted or sorted(predicted) != sorted(gold):
        return 0, 0
    pairs = list(combinations(gold, 2))
    correct = sum(predicted.index(a) < predicted.index(b) for a, b in pairs)
    return int(gold == predicted), correct / len(pairs)


def key(row):
    return row['benchmark'], row['source'], str(row['id'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gold', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    args = parser.parse_args()
    gold = {}
    for line in args.gold.read_text(encoding='utf8').splitlines():
        row = json.loads(line)
        if key(row) in gold or len(normalize(row['gold_intents'])) < 2:
            raise ValueError(key(row))
        gold[key(row)] = row
    if not gold:
        parser.error('Empty gold file')
    models = {}
    for line in args.predictions.read_text(encoding='utf8').splitlines():
        row = json.loads(line)
        k = key(row)
        if k not in gold:
            continue
        if row['request_hash'] != hashlib.sha256(gold[k]['request'].encode()).hexdigest():
            raise ValueError(f'Changed request: {k}')
        predictions = models.setdefault(row['model'], {})
        if row['status'] == 'ok':
            if k in predictions:
                raise ValueError(f'Duplicate successful prediction: {k}')
            predictions[k] = normalize(row['intents'])
    if not models:
        parser.error('No matching predictions')
    for model, predictions in models.items():
        for group in ['all', 'direct', 'reverse']:
            rows = [r for r in gold.values() if group == 'all' or r.get('mention_order') == group]
            if not rows:
                continue
            valid = exact = pairs = 0
            for r in rows:
                expected = r['gold_intents']
                pred = predictions.get(key(r), [])
                valid += sorted(pred) == sorted(expected)
                match, fraction = score(expected, pred)
                exact += match
                pairs += fraction
            n = len(rows)
            print(f'{model} {group}: valid={valid}/{n} ordered_exact={exact/n:.3f} pairwise={pairs/n:.3f}')


if __name__ == '__main__':
    main()
