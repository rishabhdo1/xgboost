import csv
from pathlib import Path

p = Path('results')
print('exists', p.exists())
for name in ['overall_comparison.csv', 'final_attack_comparison.csv']:
    path = p / name
    print(name, path.exists(), path.stat().st_size if path.exists() else None)
    if path.exists():
        with open(path, encoding='utf-8-sig', newline='') as f:
            rows = list(csv.reader(f))
        print('rows', len(rows))
        if rows:
            print('header', rows[0])
            for row in rows[1:3]:
                print(row)
