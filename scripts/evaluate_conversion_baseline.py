import json
import sqlite3
from contextlib import closing
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from train_conversion_baseline import FEATURES, MODEL_PATH, PROJECT_ROOT


VALIDATION_DB = PROJECT_ROOT / 'data/model_splits/validation.sqlite'
OUTPUT = PROJECT_ROOT / 'outputs/conversion_baseline_validation.json'
COVERAGE = 0.20
TIE_SEED = 20261123
PER_10K = 10_000
Z_95 = 1.96


def top_k_mask(scores, selected_count, tie_order):
    ranking = np.lexsort((tie_order, -scores))
    selected = np.zeros(len(scores), dtype=bool)
    selected[ranking[:selected_count]] = True
    return selected


def estimate_gap(selected, treatment, conversion):
    observation_terms = np.zeros(len(treatment))
    groups = {}
    for assignment, name, sign in ((0, 'control', -1), (1, 'eligible', 1)):
        subgroup = selected & (treatment == assignment)
        count = int(subgroup.sum())
        if not count:
            raise ValueError(f'No users in {name} for this policy')
        conversions = int(conversion[subgroup].sum())
        rate = conversions / count
        groups[name] = {'users': count, 'converted_users': conversions, 'conversion_rate': rate}
        observation_terms[subgroup] = sign * (conversion[subgroup] - rate) / count

    gap = groups['eligible']['conversion_rate'] - groups['control']['conversion_rate']
    return gap, groups, observation_terms


def effect_summary(gap, observation_terms, coverage):
    standard_error = float(np.linalg.norm(observation_terms))
    bounds = (gap - Z_95 * standard_error, gap + Z_95 * standard_error)
    return {
        'per_10k_selected': gap * PER_10K,
        'ci95_per_10k_selected': [bound * PER_10K for bound in bounds],
        'per_10k_candidates': coverage * gap * PER_10K,
        'ci95_per_10k_candidates': [coverage * bound * PER_10K for bound in bounds],
    }


def main():
    model = joblib.load(MODEL_PATH)
    if model['features'] != FEATURES or model['training_treatment'] != 1:
        raise ValueError('Unexpected conversion model')
    query = f"SELECT {', '.join(FEATURES)}, treatment, conversion FROM experiment ORDER BY source_row"
    with closing(sqlite3.connect(VALIDATION_DB.as_uri() + '?mode=ro', uri=True)) as db:
        data = pd.read_sql_query(query, db)

    treatment = data.pop('treatment').to_numpy()
    conversion = data.pop('conversion').to_numpy()
    selected_count = int(len(data) * COVERAGE)
    coverage = selected_count / len(data)
    with threadpool_limits(limits=2):
        scores = model['pipeline'].predict_proba(data)[:, 1]
    tie_order = np.random.default_rng(TIE_SEED).permutation(len(data))
    f0_selected = top_k_mask(-data['f0'].to_numpy(), selected_count, tie_order)
    model_selected = top_k_mask(scores, selected_count, tie_order)

    f0_gap, f0_groups, f0_terms = estimate_gap(f0_selected, treatment, conversion)
    model_gap, model_groups, model_terms = estimate_gap(model_selected, treatment, conversion)
    results = {
        'data': VALIDATION_DB.relative_to(PROJECT_ROOT).as_posix(),
        'candidates': len(data),
        'selected_per_policy': selected_count,
        'coverage': coverage,
        'shared_selected_users': int(np.count_nonzero(f0_selected & model_selected)),
        'tie_seed': TIE_SEED,
        'f0_lowest': {'groups': f0_groups, **effect_summary(f0_gap, f0_terms, coverage)},
        'conversion_score_highest': {'groups': model_groups, **effect_summary(model_gap, model_terms, coverage)},
        'conversion_model_minus_f0': effect_summary(model_gap - f0_gap, model_terms - f0_terms, coverage),
        'ci_method': 'Normal approximation, treating selections and coverage as fixed. '
                     'Policy contrast uses shared row-level residuals to account for overlapping selections.',
    }
    formatted = json.dumps(results, indent=2, allow_nan=False)
    OUTPUT.write_text(formatted + '\n', encoding='utf-8')
    print(formatted)


if __name__ == '__main__':
    main()
