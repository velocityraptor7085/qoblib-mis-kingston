"""Fetch pinned public DIMACS data only. No downloaded code is imported or executed."""
import csv
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
REV = 'd50de5a4153261a0f1e0d184b38b11537f3c2fef'
BASE = f'https://raw.githubusercontent.com/ZIB-AOPT/QOBLIB/{REV}/07-independentset/instances/'


def fetch(row):
    name = row['instance']
    if not re.fullmatch('[a-zA-Z0-9_-]+', name):
        raise ValueError(name)
    url = BASE + name + '.gph'
    if url != row['graph_url_at_snapshot']:
        raise ValueError(url)
    dst = ROOT / 'graphs' / name / (name + '.gph')
    if dst.is_file():
        data = dst.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            data = response.read(100_000_000)
        if not re.search(rb'^p\s+edge\s+\d+\s+\d+', data, re.M):
            raise ValueError('Expected DIMACS edge data: ' + name)
    digest = hashlib.sha256(data).hexdigest()
    if name in expected and digest != expected[name]:
        raise ValueError('Checksum mismatch: ' + name)
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open('xb') as f:
            f.write(data)
    print(name, len(data), flush=True)
    return name, digest


if __name__ == '__main__':
    with (ROOT / 'targets.csv').open() as f:
        rows = list(csv.DictReader(f))
    lock = ROOT / 'graphs.sha256'
    expected = dict(line.split() for line in lock.read_text().splitlines()) if lock.exists() else {}
    if len(rows) != 50 or (expected and set(expected) != {r['instance'] for r in rows}):
        raise ValueError('Unexpected suite')
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(fetch, rows))
    if not lock.exists():
        with lock.open('x') as f:
            for name, digest in results:
                print(name, digest, file=f)
    print('Checked', len(results), 'files at', REV)
