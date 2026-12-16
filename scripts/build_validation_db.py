import gzip
import hashlib
import random
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

from build_practice_db import FEATURES, LABELS, SAMPLE_ROWS, SEED, SOURCE, SOURCE_ROWS, SOURCE_SHA256


TARGET = Path(__file__).resolve().parents[1] / 'data/sample/criteo_validation_1500k.sqlite'
VALIDATION_ROWS = 1_500_000
VALIDATION_SEED = 20261119


def validation_records():
    discovery_indices = set(random.Random(SEED).sample(range(SOURCE_ROWS), SAMPLE_ROWS))
    rng = random.Random(VALIDATION_SEED)
    eligible_left = SOURCE_ROWS - SAMPLE_ROWS
    to_select = VALIDATION_ROWS
    with gzip.open(SOURCE, 'rb') as stream:
        header = stream.readline().decode('ascii').strip().split(',')
        if header != FEATURES + LABELS:
            raise ValueError(f'Unexpected header: {header}')
        count = 0
        for index, line in enumerate(stream):
            count += 1
            if index in discovery_indices:
                continue
            if to_select and rng.randrange(eligible_left) < to_select:
                fields = line.rstrip(b'\r\n').split(b',')
                yield float(fields[0]), int(fields[12]), int(fields[13])
                to_select -= 1
            eligible_left -= 1
        if count != SOURCE_ROWS or eligible_left or to_select:
            raise ValueError('Unexpected source or validation row count')


def main():
    if TARGET.exists():
        raise SystemExit(f'Database already exists: {TARGET}')
    with SOURCE.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SOURCE_SHA256:
            raise ValueError('Source SHA-256 mismatch')
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=TARGET.parent, suffix='.part', delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        with closing(sqlite3.connect(staging)) as database, database:
            database.execute('PRAGMA cache_size = -4096')
            database.execute('''
                CREATE TABLE experiment (
                    f0 REAL NOT NULL,
                    treatment INTEGER NOT NULL CHECK (treatment IN (0, 1)),
                    conversion INTEGER NOT NULL CHECK (conversion IN (0, 1))
                ) STRICT
            ''')
            database.executemany('INSERT INTO experiment VALUES (?, ?, ?)', validation_records())
            count = database.execute('SELECT COUNT(*) FROM experiment').fetchone()[0]
            if count != VALIDATION_ROWS or database.execute('PRAGMA quick_check').fetchone() != ('ok',):
                raise ValueError('Validation database check failed')
        staging.rename(TARGET)
    finally:
        staging.unlink(missing_ok=True)
    print(f'{TARGET.name}: {count:,} rows; {TARGET.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
