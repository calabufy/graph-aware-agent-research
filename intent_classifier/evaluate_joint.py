"""Score joint classification and execution order without treating outages as wrong labels."""
import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from masfactory_run import normalize, JOINT_INSTRUCTIONS


def ratio(a, b):
    return f'{a/b:.3f}' if b else 'N/A'


def report(name, rows, results):
    tp = fp = fn = exact = ordered = pairs = right = multi = valid = 0
    counts = Counter()
    for row in rows:
        result = results.get(row['id'], {})
        status = result.get('error_kind') or result.get('status', 'pending')
        counts[status] += 1
        if status != 'ok':
            continue
        valid += 1
        gold, pred = row['gold_intents'], normalize(result['intents'])
        a, b = set(gold), set(pred)
        tp += len(a & b)
        fp += len(b - a)
        fn += len(a - b)
        exact += a == b
        ordered += gold == pred
        if a == b and len(a) > 1:
            multi += 1
            for x, y in combinations(gold, 2):
                pairs += 1
                right += pred.index(x) < pred.index(y)
    print(f'{name}: valid={valid}/{len(rows)} micro_F1={ratio(2*tp,2*tp+fp+fn)} '
          f'set_exact={ratio(exact,valid)} ordered_exact={ratio(ordered,valid)} '
          f'pairwise_given_set={ratio(right,pairs)} (n={multi}) '
          f'ordered_total={ordered}/{len(rows)}')
    if name == 'all':
        print(dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gold', type=Path, default=Path(__file__).with_name('joint_ru.jsonl'))
    parser.add_argument('--predictions', type=Path, required=True)
    args = parser.parse_args()
    gold = {}
    for line in args.gold.read_text(encoding='utf8').splitlines():
        row = json.loads(line)
        if row['id'] in gold:
            raise ValueError('Duplicate id')
        normalize(row['gold_intents'])
        gold[row['id']] = row
    models = {}
    prompt = hashlib.sha256(JOINT_INSTRUCTIONS.encode()).hexdigest()[:16]
    for line in args.predictions.read_text(encoding='utf8').splitlines():
        r = json.loads(line)
        g = gold[r['id']]
        if (r.get('mode') != 'joint' or r['prompt_hash'] != prompt or
                any(r[k] != g[k] for k in ('benchmark', 'source')) or
                r['request_hash'] != hashlib.sha256(g['request'].encode()).hexdigest()):
            raise ValueError(f'Incompatible run: {r["id"]}')
        results = models.setdefault(r['model'], {})
        if results.get(r['id'], {}).get('status') == 'ok':
            if r['status'] == 'ok':
                raise ValueError('Duplicate success')
            continue
        results[r['id']] = r
    if not models:
        parser.error('No predictions')
    for model, results in models.items():
        print(model)
        report('all', gold.values(), results)
        for field in ('variant', 'length'):
            groups = {}
            for row in gold.values():
                name = row['variant'] if field == 'variant' else str(len(row['gold_intents'])) + ' intents'
                groups.setdefault(name, []).append(row)
            for name in sorted(groups):
                report(name, groups[name], results)


if __name__ == '__main__':
    main()
