import sqlite3
from contextlib import closing

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from train_conversion_baseline import FEATURES, MODEL_PATH, PROJECT_ROOT, TRAIN_DB


UPLIFT_MODEL_PATH = PROJECT_ROOT / 'outputs/uplift_baseline.joblib'


def main():
    eligible_model = joblib.load(MODEL_PATH)
    if (
        eligible_model['features'] != FEATURES
        or eligible_model['training_treatment'] != 1
        or eligible_model['target'] != 'conversion'
    ):
        raise ValueError('Unexpected eligible conversion model')

    with closing(sqlite3.connect(TRAIN_DB.as_uri() + '?mode=ro', uri=True)) as db:
        data = pd.read_sql_query(
            f"SELECT {', '.join(FEATURES)}, conversion FROM experiment WHERE treatment = 0",
            db,
        )
    labels = data.pop('conversion')
    control_pipeline = clone(eligible_model['pipeline'])
    with threadpool_limits(limits=2):
        control_pipeline.fit(data, labels)

    joblib.dump({
        'features': FEATURES,
        'target': 'conversion',
        'eligible_pipeline': eligible_model['pipeline'],
        'control_pipeline': control_pipeline,
        'eligible_training_rows': eligible_model['training_rows'],
        'eligible_positive_rows': eligible_model['positive_rows'],
        'control_training_rows': len(labels),
        'control_positive_rows': int(labels.sum()),
        'sklearn_version': sklearn.__version__,
    }, UPLIFT_MODEL_PATH)
    print(f'Control training: {len(labels):,} rows, {labels.sum():,} conversions ({labels.mean():.3%})')
    print(f'Saved model: {UPLIFT_MODEL_PATH.relative_to(PROJECT_ROOT).as_posix()}')


if __name__ == '__main__':
    main()
