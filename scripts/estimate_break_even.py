import sqlite3
from contextlib import closing
from math import sqrt
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALIDATION_DB = PROJECT_ROOT / 'data/sample/criteo_validation_1500k.sqlite'
VALIDATION_SQL = PROJECT_ROOT / 'scripts/validate_f0_rule.sql'
MARGINS = (50, 100, 200)
TARGET_USERS = 10_000
Z_95 = 1.96


def main():
    with closing(sqlite3.connect(VALIDATION_DB.as_uri() + '?mode=ro', uri=True)) as db:
        rows = db.execute(VALIDATION_SQL.read_text(encoding='utf-8')).fetchall()

    counts = {treatment: (users, conversions) for target, treatment, users, conversions, _ in rows if target == 1}
    control_users, control_conversions = counts[0]
    eligible_users, eligible_conversions = counts[1]
    control_rate = control_conversions / control_users
    eligible_rate = eligible_conversions / eligible_users
    gap = eligible_rate - control_rate
    standard_error = sqrt(
        control_rate * (1 - control_rate) / control_users
        + eligible_rate * (1 - eligible_rate) / eligible_users
    )
    lower, upper = gap - Z_95 * standard_error, gap + Z_95 * standard_error

    print(f'Control: {control_conversions:,} / {control_users:,}')
    print(f'Eligible: {eligible_conversions:,} / {eligible_users:,}')
    print(f'Conversions per {TARGET_USERS:,}: {gap * TARGET_USERS:.2f} '
          f'(approx. 95% CI: {lower * TARGET_USERS:.2f} to {upper * TARGET_USERS:.2f})')
    print(f'\n| Margin (CNY per incremental converted user) | Break-even (CNY per {TARGET_USERS:,} target users) | Approx. 95% CI (CNY) |')
    print('|---:|---:|---:|')
    for margin in MARGINS:
        point, low, high = (value * TARGET_USERS * margin for value in (gap, lower, upper))
        print(f'| {margin} | {point:,.0f} | {low:,.0f} to {high:,.0f} |')


if __name__ == '__main__':
    main()
