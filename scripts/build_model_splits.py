import gzip
import hashlib
import random
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

from build_practice_db import FEATURES, LABELS, SAMPLE_ROWS, SEED, SOURCE, SOURCE_ROWS, SOURCE_SHA256
from build_validation_db import VALIDATION_ROWS, VALIDATION_SEED


OUTPUT = Path(__file__).resolve().parents[1] / 'data/model_splits'
SPLIT_SIZES = {'train': 800_000, 'validation': 300_000, 'test': 900_000}
SPLIT_SEED = 20261123
BATCH_SIZE = 4096


def split_records():
    discovery_indices = set(random.Random(SEED).sample(range(SOURCE_ROWS), SAMPLE_ROWS))
    old_rng = random.Random(VALIDATION_SEED)
    old_eligible = SOURCE_ROWS - SAMPLE_ROWS
    old_needed = VALIDATION_ROWS

    rng = random.Random(SPLIT_SEED)
    eligible = SOURCE_ROWS - SAMPLE_ROWS - VALIDATION_ROWS
    quotas = SPLIT_SIZES.copy()
    with gzip.open(SOURCE, 'rb') as stream:
        header = stream.readline().decode('ascii').strip().split(',')
        if header != FEATURES + LABELS:
            raise ValueError(f'Unexpected header: {header}')

        source_row = 0
        for source_row, line in enumerate(stream, start=1):
            if source_row - 1 in discovery_indices:
                continue

            in_old_validation = old_needed > 0 and old_rng.randrange(old_eligible) < old_needed
            old_eligible -= 1
            if in_old_validation:
                old_needed -= 1
                continue

            draw = rng.randrange(eligible)
            eligible -= 1
            for split, quota in quotas.items():
                if draw < quota:
                    fields = line.split(b',', len(FEATURES) + 2)
                    values = tuple(float(value) for value in fields[:len(FEATURES)])
                    treatment, conversion = map(int, fields[len(FEATURES):len(FEATURES) + 2])
                    quotas[split] -= 1
                    yield split, (source_row, *values, treatment, conversion)
                    break
                draw -= quota

    if source_row != SOURCE_ROWS or old_eligible or old_needed or eligible or any(quotas.values()):
        raise ValueError('Unexpected source or split row count')


def write_splits(staging):
    with ExitStack() as stack:
        connections = {}
        batches = {split: [] for split in SPLIT_SIZES}
        features = ', '.join(f'{name} REAL NOT NULL' for name in FEATURES)
        placeholders = ', '.join('?' for _ in range(len(FEATURES) + 3))
        insert = f'INSERT INTO experiment VALUES ({placeholders})'

        for split in SPLIT_SIZES:
            db = stack.enter_context(closing(sqlite3.connect(staging / f'{split}.sqlite')))
            stack.enter_context(db)
            db.execute('PRAGMA cache_size = -4096')
            db.execute(f'''CREATE TABLE experiment (
                source_row INTEGER PRIMARY KEY,
                {features},
                treatment INTEGER NOT NULL CHECK (treatment IN (0, 1)),
                conversion INTEGER NOT NULL CHECK (conversion IN (0, 1))
            ) STRICT''')
            connections[split] = db

        for split, record in split_records():
            batch = batches[split]
            batch.append(record)
            if len(batch) >= BATCH_SIZE:
                connections[split].executemany(insert, batch)
                batch.clear()

        for split, db in connections.items():
            db.executemany(insert, batches[split])
            count = db.execute('SELECT COUNT(*) FROM experiment').fetchone()[0]
            if count != SPLIT_SIZES[split] or db.execute('PRAGMA quick_check').fetchone() != ('ok',):
                raise ValueError(f'Split validation failed: {split}')


def main():
    if OUTPUT.exists():
        raise SystemExit(f'Output already exists: {OUTPUT}')

    with SOURCE.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SOURCE_SHA256:
            raise ValueError('Source SHA-256 mismatch')

    with TemporaryDirectory(prefix='.model_splits_', dir=OUTPUT.parent) as temporary:
        staging = Path(temporary) / 'ready'
        staging.mkdir()
        write_splits(staging)
        staging.rename(OUTPUT)

    for split, count in SPLIT_SIZES.items():
        path = OUTPUT / f'{split}.sqlite'
        print(f'{path.name}: {count:,} rows; {path.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
