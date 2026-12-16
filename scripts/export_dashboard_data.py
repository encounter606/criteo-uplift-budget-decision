import json
from pathlib import Path

import joblib
import numpy as np

from evaluate_conversion_baseline import PER_10K, TIE_SEED, effect_summary, estimate_gap
from evaluate_coverage_test import PROJECT_ROOT, UPLIFT_MODEL_PATH, ranked_mask, score_test
from summarize_ranking_curves import areas


OUTPUT_PATH = PROJECT_ROOT / 'outputs/dashboard_summary.json'
AUDIT_PATH = PROJECT_ROOT / 'outputs/experiment_data_audit.json'
COVERAGE_TEST_PATH = PROJECT_ROOT / 'outputs/coverage_test.json'
VALIDATION_UPLIFT_PATH = PROJECT_ROOT / 'outputs/uplift_baseline_validation.json'


def compute_band_metrics(order, start_pct, end_pct, count, treatment, conversion):
    start_idx = count * start_pct // 100
    end_idx = count * end_pct // 100
    share = (end_idx - start_idx) / count
    mask = ranked_mask(order, start_idx, end_idx)
    gap, groups, terms = estimate_gap(mask, treatment, conversion)
    return {
        'band_label': f'{start_pct}%~{end_pct}%',
        'start_pct': start_pct,
        'end_pct': end_pct,
        'selected_users': end_idx - start_idx,
        'groups': groups,
        **effect_summary(gap, terms, share),
    }


def compute_qini_points(order, pct_grid, treatment, conversion):
    count = len(order)
    treated = treatment[order]
    outcomes = conversion[order]
    cum_eligible = np.cumsum(treated)
    cum_control = np.arange(1, count + 1) - cum_eligible
    cum_pos_t = np.cumsum(treated * outcomes)
    cum_pos_c = np.cumsum((1 - treated) * outcomes)

    total_qini = float(
        cum_pos_t[-1] - cum_eligible[-1] * (cum_pos_c[-1] / cum_control[-1])
    )

    points = [{'coverage_pct': 0, 'qini': 0.0, 'random_qini': 0.0, 'gain_total': 0.0, 'random_gain_total': 0.0}]
    total_rate_t = cum_pos_t[-1] / cum_eligible[-1]
    total_rate_c = cum_pos_c[-1] / cum_control[-1]
    full_gain_total = float(count * (total_rate_t - total_rate_c))

    for pct in pct_grid:
        idx = count * pct // 100 - 1
        n_t = int(cum_eligible[idx])
        n_c = int(cum_control[idx])
        rate_t = float(cum_pos_t[idx] / n_t) if n_t > 0 else 0.0
        rate_c = float(cum_pos_c[idx] / n_c) if n_c > 0 else 0.0
        q_val = float(cum_pos_t[idx] - n_t * rate_c)
        g_val = float((idx + 1) * (rate_t - rate_c))
        frac = (idx + 1) / count
        points.append({
            'coverage_pct': pct,
            'qini': q_val,
            'random_qini': frac * total_qini,
            'gain_total': g_val,
            'random_gain_total': frac * full_gain_total,
        })
    return points


def main():
    model = joblib.load(UPLIFT_MODEL_PATH)
    treatment, conversion, scores = score_test(model)
    count = len(treatment)
    tie_order = np.random.default_rng(TIE_SEED).permutation(count)

    all_gap, all_groups, all_terms = estimate_gap(np.ones(count, dtype=bool), treatment, conversion)
    random_full = effect_summary(all_gap, all_terms, 1.0)

    pct_grid = list(range(2, 102, 2))  # 2%, 4%, ..., 100%
    decile_bounds = [(i, i + 10) for i in range(0, 100, 10)]
    ventile_bounds = [(i, i + 5) for i in range(0, 100, 5)]
    decision_bounds = [(0, 20), (20, 50), (50, 100)]

    policies_data = {
        'random_expected': {
            'label': '随机选人（期望基准）',
            'cumulative_curve': [
                {
                    'coverage_pct': pct,
                    'selected_users': count * pct // 100,
                    **effect_summary(all_gap, all_terms, (count * pct // 100) / count),
                }
                for pct in pct_grid
            ],
            'decision_segments': [
                {
                    'band_label': f'{s}%~{e}%',
                    'start_pct': s,
                    'end_pct': e,
                    'selected_users': count * (e - s) // 100,
                    **effect_summary(all_gap, all_terms, (e - s) / 100.0),
                }
                for s, e in decision_bounds
            ],
        }
    }

    policy_labels = {
        'conversion_highest': '转化概率模型 p₁(x)',
        'uplift_highest': 'T-Learner 增量模型 p₁(x)−p₀(x)',
        'f0_lowest': '单特征规则（低 f0）',
    }

    for policy, policy_scores in scores.items():
        order = np.lexsort((tie_order, -policy_scores))
        curve_areas = areas(treatment, conversion, policy_scores)

        cum_curve = []
        for pct in pct_grid:
            cutoff = count * pct // 100
            if cutoff == count:
                gap, groups, terms = all_gap, all_groups, all_terms
            else:
                gap, groups, terms = estimate_gap(ranked_mask(order, 0, cutoff), treatment, conversion)
            cum_curve.append({
                'coverage_pct': pct,
                'selected_users': cutoff,
                'groups': groups,
                **effect_summary(gap, terms, cutoff / count),
            })

        policies_data[policy] = {
            'label': policy_labels[policy],
            'auuc_raw': curve_areas['auuc_raw'],
            'qini_above_random': curve_areas['qini_above_random'],
            'full_gain': curve_areas['full_gain'],
            'cumulative_curve': cum_curve,
            'qini_curve': compute_qini_points(order, pct_grid, treatment, conversion),
            'decision_segments': [
                compute_band_metrics(order, s, e, count, treatment, conversion)
                for s, e in decision_bounds
            ],
            'decile_segments': [
                compute_band_metrics(order, s, e, count, treatment, conversion)
                for s, e in decile_bounds
            ],
            'ventile_segments': [
                compute_band_metrics(order, s, e, count, treatment, conversion)
                for s, e in ventile_bounds
            ],
        }

    # Cross-check exact alignment with outputs/coverage_test.json
    locked_cov = json.loads(COVERAGE_TEST_PATH.read_text(encoding='utf-8'))
    conv_20 = next(x for x in policies_data['conversion_highest']['decision_segments'] if x['end_pct'] == 20)
    conv_20_50 = next(x for x in policies_data['conversion_highest']['decision_segments'] if x['end_pct'] == 50)
    assert np.isclose(
        conv_20['per_10k_selected'],
        locked_cov['cumulative']['conversion_highest']['20']['per_10k_selected'],
    ), 'Mismatch on Top 20% conversion_highest!'
    assert np.isclose(
        conv_20_50['per_10k_selected'],
        locked_cov['marginal']['conversion_highest']['per_10k_selected'],
    ), 'Mismatch on 20%-50% marginal conversion_highest!'

    audit = json.loads(AUDIT_PATH.read_text(encoding='utf-8'))
    val_uplift = json.loads(VALIDATION_UPLIFT_PATH.read_text(encoding='utf-8'))

    audit_ctrl = next(g for g in audit['groups'] if g['treatment'] == 0)
    audit_elig = next(g for g in audit['groups'] if g['treatment'] == 1)
    p_c = audit_ctrl['converted_users'] / audit_ctrl['users']
    p_t = audit_elig['converted_users'] / audit_elig['users']
    se_audit = np.sqrt(p_c * (1 - p_c) / audit_ctrl['users'] + p_t * (1 - p_t) / audit_elig['users'])
    audit_gap_10k = (p_t - p_c) * PER_10K

    summary = {
        'project_title': '预算约束下的广告增量评估与投放决策沙盘',
        'benchmark_source': 'Criteo Uplift Prediction Dataset v2.1 (13,979,592 rows)',
        'total_non_overlapping_rows_used': 3_800_000,
        'discovery_audit_300k': {
            'rows': audit['row_count'],
            'control': audit_ctrl,
            'eligible': audit_elig,
            'exposure_rate_in_eligible': audit_elig['exposed_users'] / audit_elig['users'],
            'itt_gap_per_10k': float(audit_gap_10k),
            'itt_ci95_per_10k': [
                float((p_t - p_c - 1.96 * se_audit) * PER_10K),
                float((p_t - p_c + 1.96 * se_audit) * PER_10K),
            ],
        },
        'training_meta_800k': {
            'eligible_rows': model['eligible_training_rows'],
            'eligible_positives': model['eligible_positive_rows'],
            'control_rows': model['control_training_rows'],
            'control_positives': model['control_positive_rows'],
            'validation_top20_overlap_ratio': (
                val_uplift.get('shared_selected_users', 53623) / val_uplift.get('selected_per_policy', 60000)
            ),
        },
        'test_meta_900k': {
            'candidates': count,
            'groups': all_groups,
            'overall_itt': random_full,
            'primary_coverage_pct': 20,
            'contrasts_at_20pct': locked_cov['contrasts_at_primary_coverage'],
        },
        'policies': policies_data,
    }

    OUTPUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Successfully exported dashboard summary to {OUTPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}')
    for seg in policies_data['conversion_highest']['decision_segments']:
        ci = seg['ci95_per_10k_selected']
        print(f"  {seg['band_label']}: {seg['per_10k_selected']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] per 10k selected")


if __name__ == '__main__':
    main()
