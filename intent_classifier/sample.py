#!/usr/bin/env python3
"""Create a reproducible sample for independent manual annotation."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('intent_classifier/data/requests.jsonl'))
    p.add_argument('--output', type=Path, default=Path('intent_classifier/data/gold_sample.jsonl'))
    p.add_argument('--per-benchmark', type=int, default=30)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.per_benchmark < 1:
        p.error('--per-benchmark must be positive')
    rng = random.Random(args.seed)
    samples, totals = {}, Counter()
    with args.input.open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            bench = row['benchmark']
            totals[bench] += 1
            bucket = samples.setdefault(bench, [])
            if len(bucket) < args.per_benchmark:
                bucket.append(row)
            else:
                i = rng.randrange(totals[bench])
                if i < args.per_benchmark:
                    bucket[i] = row
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        p.error('Output already exists; choose a different --output to protect annotations')
    with args.output.open('w', encoding='utf-8') as f:
        for bench in sorted(samples):
            for row in samples[bench]:
                row['gold_intents'] = None
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print('Sample counts:', {k: len(v) for k, v in samples.items()})

if __name__ == '__main__':
    main()
