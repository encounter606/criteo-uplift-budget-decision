import json
import sqlite3
from contextlib import closing
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/sample/criteo_300k.sqlite'
OUTPUT = ROOT / 'outputs/experiment_data_audit.json'
EXPECTED_ROWS = 300_000
LABELS = ('treatment', 'conversion', 'visit', 'exposure')
COLUMNS = tuple(f'f{index}' for index in range(12)) + LABELS


def audit(db):
    actual_columns = {row[1] for row in db.execute('PRAGMA table_info(experiment)')}
    missing_columns = sorted(set(COLUMNS) - actual_columns)
    checks = {'required_columns': not missing_columns}
    report = {
        'status': 'fail',
        'checks': checks,
        'missing_columns': missing_columns,
        'limits': ['The original planned allocation ratio is unavailable; SRM is not assessed.'],
    }
    if missing_columns:
        return report

    null_counts = ', '.join(f'COUNT(*) - COUNT({column})' for column in COLUMNS)
    invalid_counts = ', '.join(f'COUNT(CASE WHEN {label} NOT IN (0, 1) THEN 1 END)' for label in LABELS)
    total, *counts = db.execute(
        f'SELECT COUNT(*), {null_counts}, {invalid_counts} FROM experiment'
    ).fetchone()
    nulls = dict(zip(COLUMNS, counts[:len(COLUMNS)]))
    invalid = dict(zip(LABELS, counts[len(COLUMNS):]))
    groups = [
        {
            'treatment': group,
            'users': users,
            'converted_users': conversions,
            'exposed_users': exposures,
        }
        for group, users, conversions, exposures in db.execute('''
            SELECT treatment, COUNT(*),
                   COUNT(CASE WHEN conversion = 1 THEN 1 END),
                   COUNT(CASE WHEN exposure = 1 THEN 1 END)
            FROM experiment
            GROUP BY treatment
            ORDER BY treatment
        ''')
    ]
    checks.update({
        'expected_sample_size': total == EXPECTED_ROWS,
        'no_missing_values': not any(nulls.values()),
        'binary_labels': not any(invalid.values()),
        'both_assignment_groups_present': {group['treatment'] for group in groups} == {0, 1},
        'no_recorded_control_exposure': not any(
            group['treatment'] == 0 and group['exposed_users'] > 0 for group in groups
        ),
    })
    report.update({
        'status': 'pass' if all(checks.values()) else 'fail',
        'expected_rows': EXPECTED_ROWS,
        'row_count': total,
        'null_counts': nulls,
        'invalid_label_counts': invalid,
        'groups': groups,
    })
    return report


def main():
    with closing(sqlite3.connect(SOURCE.as_uri() + '?mode=ro', uri=True)) as db:
        report = audit(db)
    report['source'] = SOURCE.relative_to(ROOT).as_posix()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f"Audit {report['status']}: {OUTPUT.relative_to(ROOT).as_posix()}")
    return 0 if report['status'] == 'pass' else 1


if __name__ == '__main__':
    raise SystemExit(main())
