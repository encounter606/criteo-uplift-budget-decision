import json
import sqlite3
from contextlib import closing

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_conversion_baseline import (
    COVERAGE,
    TIE_SEED,
    VALIDATION_DB,
    effect_summary,
    estimate_gap,
    top_k_mask,
)
from train_uplift_baseline import FEATURES, PROJECT_ROOT, UPLIFT_MODEL_PATH


OUTPUT = PROJECT_ROOT / 'outputs/uplift_baseline_validation.json'


def main():
    model = joblib.load(UPLIFT_MODEL_PATH)
    if model['features'] != FEATURES or model['target'] != 'conversion':
        raise ValueError('Unexpected uplift model')
    query = f"SELECT {', '.join(FEATURES)}, treatment, conversion FROM experiment ORDER BY source_row"
    with closing(sqlite3.connect(VALIDATION_DB.as_uri() + '?mode=ro', uri=True)) as db:
        data = pd.read_sql_query(query, db)

    treatment = data.pop('treatment').to_numpy()
    conversion = data.pop('conversion').to_numpy()
    with threadpool_limits(limits=2):
        eligible_scores = model['eligible_pipeline'].predict_proba(data)[:, 1]
        control_scores = model['control_pipeline'].predict_proba(data)[:, 1]
    uplift_scores = eligible_scores - control_scores

    selected_count = int(len(data) * COVERAGE)
    coverage = selected_count / len(data)
    tie_order = np.random.default_rng(TIE_SEED).permutation(len(data))
    conversion_selected = top_k_mask(eligible_scores, selected_count, tie_order)
    uplift_selected = top_k_mask(uplift_scores, selected_count, tie_order)
    conversion_gap, conversion_groups, conversion_terms = estimate_gap(conversion_selected, treatment, conversion)
    uplift_gap, uplift_groups, uplift_terms = estimate_gap(uplift_selected, treatment, conversion)

    results = {
        'data': VALIDATION_DB.relative_to(PROJECT_ROOT).as_posix(),
        'candidates': len(data),
        'selected_per_policy': selected_count,
        'coverage': coverage,
        'shared_selected_users': int(np.count_nonzero(conversion_selected & uplift_selected)),
        'tie_seed': TIE_SEED,
        'conversion_score_highest': {'groups': conversion_groups, **effect_summary(conversion_gap, conversion_terms, coverage)},
        'uplift_score_highest': {'groups': uplift_groups, **effect_summary(uplift_gap, uplift_terms, coverage)},
        'uplift_minus_conversion': effect_summary(uplift_gap - conversion_gap, uplift_terms - conversion_terms, coverage),
        'primary_unit': 'conversion gap per 10,000 selected users, eligible assignment minus control',
        'ci_method': 'Normal approximation conditional on fitted scores, selections and coverage; '
                     'shared row-level residuals account for overlapping selections.',
    }
    formatted = json.dumps(results, indent=2, allow_nan=False)
    OUTPUT.write_text(formatted + '\n', encoding='utf-8')
    print(formatted)


if __name__ == '__main__':
    main()
