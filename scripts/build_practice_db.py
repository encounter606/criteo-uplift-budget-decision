import gzip
import hashlib
import random
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/raw/criteo-research-uplift-v2.1.csv.gz'
TARGET = ROOT / 'data/sample/criteo_300k.sqlite'
SOURCE_SHA256 = '2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc'
SOURCE_ROWS = 13_979_592
SAMPLE_ROWS = 300_000
SEED = 20261118
FEATURES = [f'f{index}' for index in range(12)]
LABELS = ['treatment', 'conversion', 'visit', 'exposure']


def selected_records():
    selected = set(random.Random(SEED).sample(range(SOURCE_ROWS), SAMPLE_ROWS))
    with gzip.open(SOURCE, 'rb') as stream:
        header = stream.readline().decode('ascii').strip().split(',')
        if header != FEATURES + LABELS:
            raise ValueError(f'Unexpected header: {header}')
        rows_seen = 0
        for rows_seen, line in enumerate(stream, start=1):
            if rows_seen - 1 in selected:
                values = line.rstrip(b'\r\n').split(b',')
                yield tuple(value.decode('ascii') if value else None for value in values)
        if rows_seen != SOURCE_ROWS:
            raise ValueError(f'Expected {SOURCE_ROWS} rows; found {rows_seen}')


def main():
    if TARGET.exists():
        raise SystemExit(f'Database already exists: {TARGET}')
    with SOURCE.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SOURCE_SHA256:
            raise ValueError('Source SHA-256 mismatch')
    TARGET.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=TARGET.parent, suffix='.part', delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        with closing(sqlite3.connect(staging)) as database, database:
            database.execute('PRAGMA cache_size = -4096')
            columns = [f'{name} REAL' for name in FEATURES] + [f'{name} INTEGER' for name in LABELS]
            database.execute(f"CREATE TABLE experiment ({', '.join(columns)}) STRICT")
            slots = ','.join('?' for _ in columns)
            database.executemany(f'INSERT INTO experiment VALUES ({slots})', selected_records())
            count = database.execute('SELECT COUNT(*) FROM experiment').fetchone()[0]
            if count != SAMPLE_ROWS or database.execute('PRAGMA quick_check').fetchone() != ('ok',):
                raise ValueError('Practice database validation failed')
        staging.rename(TARGET)
    finally:
        staging.unlink(missing_ok=True)
    print(f'{TARGET}: {count:,} rows; {TARGET.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
