import hashlib
import json
import sqlite3
from contextlib import closing

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_conversion_baseline import TIE_SEED, effect_summary, estimate_gap
from train_uplift_baseline import FEATURES, PROJECT_ROOT, UPLIFT_MODEL_PATH


TEST_DB = PROJECT_ROOT / 'data/model_splits/test.sqlite'
OUTPUT = PROJECT_ROOT / 'outputs/coverage_test.json'
COVERAGE_PCT = (10, 20, 50, 100)
PRIMARY_PCT = 20
BAND_PCT = (20, 50)
CHUNK_SIZE = 50_000


def score_test(model):
    query = f"SELECT {', '.join(FEATURES)}, treatment, conversion FROM experiment ORDER BY source_row"
    chunks = []
    with closing(sqlite3.connect(TEST_DB.as_uri() + '?mode=ro', uri=True)) as db, threadpool_limits(limits=2):
        for data in pd.read_sql_query(query, db, chunksize=CHUNK_SIZE):
            treatment = data.pop('treatment').to_numpy(dtype=np.int8)
            conversion = data.pop('conversion').to_numpy(dtype=np.int8)
            eligible = model['eligible_pipeline'].predict_proba(data)[:, 1].copy()
            control = model['control_pipeline'].predict_proba(data)[:, 1]
            chunks.append((treatment, conversion, -data['f0'].to_numpy(), eligible, eligible - control))
    treatment, conversion, *scores = (np.concatenate(column) for column in zip(*chunks))
    return treatment, conversion, dict(zip(('f0_lowest', 'conversion_highest', 'uplift_highest'), scores))


def ranked_mask(order, start, stop):
    selected = np.zeros(len(order), dtype=bool)
    selected[order[start:stop]] = True
    return selected


def main():
    model = joblib.load(UPLIFT_MODEL_PATH)
    if model['features'] != FEATURES or model['target'] != 'conversion':
        raise ValueError('Unexpected uplift model')
    treatment, conversion, scores = score_test(model)
    count = len(treatment)
    cutoffs = {pct: count * pct // 100 for pct in COVERAGE_PCT}
    tie_order = np.random.default_rng(TIE_SEED).permutation(count)
    all_gap, all_groups, all_terms = estimate_gap(np.ones(count, dtype=bool), treatment, conversion)
    cumulative = {'random_expected': {
        pct: {'selected_users': cutoff, **effect_summary(all_gap, all_terms, cutoff / count)}
        for pct, cutoff in cutoffs.items()
    }}

    lower, upper = BAND_PCT
    band_start, band_stop = cutoffs[lower], cutoffs[upper]
    band_share = (band_stop - band_start) / count
    marginal = {'random_expected': {
        'additional_users': band_stop - band_start,
        **effect_summary(all_gap, all_terms, band_share),
    }}
    primary = {'random_expected': (all_gap, all_terms)}
    for policy, policy_scores in scores.items():
        order = np.lexsort((tie_order, -policy_scores))
        cumulative[policy] = {}
        for pct, cutoff in cutoffs.items():
            if cutoff == count:
                gap, groups, terms = all_gap, all_groups, all_terms
            else:
                gap, groups, terms = estimate_gap(ranked_mask(order, 0, cutoff), treatment, conversion)
            cumulative[policy][pct] = {
                'selected_users': cutoff, 'groups': groups, **effect_summary(gap, terms, cutoff / count),
            }
            if pct == PRIMARY_PCT:
                primary[policy] = gap, terms

        new_users = ranked_mask(order, band_start, band_stop)
        gap, groups, terms = estimate_gap(new_users, treatment, conversion)
        marginal[policy] = {
            'additional_users': band_stop - band_start, 'groups': groups,
            **effect_summary(gap, terms, band_share),
        }

    contrasts = {}
    primary_share = cutoffs[PRIMARY_PCT] / count
    for left, right in (
        ('conversion_highest', 'random_expected'),
        ('conversion_highest', 'f0_lowest'),
        ('uplift_highest', 'conversion_highest'),
    ):
        left_gap, left_terms = primary[left]
        right_gap, right_terms = primary[right]
        contrasts[f'{left}_minus_{right}'] = effect_summary(
            left_gap - right_gap, left_terms - right_terms, primary_share,
        )

    results = {
        'data': TEST_DB.relative_to(PROJECT_ROOT).as_posix(),
        'candidates': count,
        'model_sha256': hashlib.sha256(UPLIFT_MODEL_PATH.read_bytes()).hexdigest(),
        'tie_seed': TIE_SEED,
        'coverage_grid_pct': COVERAGE_PCT,
        'primary_coverage_pct': PRIMARY_PCT,
        'cumulative': cumulative,
        'contrasts_at_primary_coverage': contrasts,
        'marginal_band_pct': BAND_PCT,
        'marginal': marginal,
        'notes': [
            'Random targeting uses the expected composition of a uniform draw, not one sampled list.',
            'Each estimate compares original eligible and control assignments within the relevant users. '
            'Marginal effects are estimated directly on the newly selected users.',
            'Approximate pointwise 95% intervals condition on the trained models and selected sets; '
            'paired policy contrasts account for shared users. No simultaneous coverage adjustment.',
            'Effects refer to the released benchmark sample, not the original campaign population.',
        ],
    }
    OUTPUT.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for policy, grid in cumulative.items():
        print(policy, 'per 10,000 candidates:', [round(item['per_10k_candidates'], 2) for item in grid.values()])
    print('Saved:', OUTPUT.relative_to(PROJECT_ROOT).as_posix())


if __name__ == '__main__':
    main()
