import json

import joblib
import numpy as np

from evaluate_coverage_test import PROJECT_ROOT, UPLIFT_MODEL_PATH, score_test


def areas(treatment, converted, scores):
    order = np.argsort(-scores, kind='stable')
    boundaries = np.r_[np.flatnonzero(np.diff(scores[order])), len(order) - 1]
    total = boundaries + 1
    treated = treatment[order]
    outcomes = converted[order]
    eligible = np.cumsum(treated)[boundaries]
    control = total - eligible
    positives = np.cumsum(treated * outcomes)[boundaries]
    negatives_arm_events = np.cumsum((1 - treated) * outcomes)[boundaries]
    control_rate = np.divide(negatives_arm_events, control, out=np.zeros(len(total)), where=control > 0)
    treated_rate = np.divide(positives, eligible, out=np.zeros(len(total)), where=eligible > 0)
    coverage = np.r_[0.0, total / len(order)]
    gain = np.r_[0.0, total * (treated_rate - control_rate)]
    qini = np.r_[0.0, positives - eligible * control_rate]
    return {
        'auuc_raw': float(np.trapezoid(gain, coverage)),
        'qini_above_random': float(np.trapezoid(qini - coverage * qini[-1], coverage)),
        'full_gain': float(gain[-1]),
    }


def main():
    treatment, converted, scores = score_test(joblib.load(UPLIFT_MODEL_PATH))
    comparisons = {name: areas(treatment, converted, score) for name, score in scores.items()}
    coverage_report = json.loads((PROJECT_ROOT / 'outputs/coverage_test.json').read_text(encoding='utf-8'))
    for name, values in comparisons.items():
        full = coverage_report['cumulative'][name]['100']['per_10k_selected']
        assert np.isclose(values['full_gain'], full * len(treatment) / 10_000)
    result = {
        'sample': 'locked test split, post-hoc descriptive evaluation, no refit',
        'rows': len(treatment),
        'definition': 'Fractional coverage axis. G(k)=k*(rate_T-rate_C); Q(k)=events_T-n_T*rate_C. '
                      'Integrate G and random-diagonal-adjusted Q by trapezoids, aggregating ties. '
                      'No perfect-model normalization. Undefined prefix rates set to zero.',
        'results': comparisons,
    }
    output = json.dumps(result, indent=2, allow_nan=False)
    (PROJECT_ROOT / 'outputs/ranking_curves.json').write_text(output + '\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
