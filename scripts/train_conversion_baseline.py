import sqlite3
from contextlib import closing
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DB = PROJECT_ROOT / 'data/model_splits/train.sqlite'
MODEL_PATH = PROJECT_ROOT / 'outputs/conversion_baseline.joblib'
FEATURES = [f'f{index}' for index in range(12)]


def main():
    with closing(sqlite3.connect(TRAIN_DB.as_uri() + '?mode=ro', uri=True)) as db:
        data = pd.read_sql_query(
            f"SELECT {', '.join(FEATURES)}, conversion FROM experiment WHERE treatment = 1",
            db,
        )

    labels = data.pop('conversion')
    training_rows = len(labels)
    positive_rows = int(labels.sum())
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    with threadpool_limits(limits=2):
        model.fit(data, labels)
        probabilities = model.predict_proba(data.head(5))[:, 1]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        'pipeline': model,
        'features': FEATURES,
        'training_treatment': 1,
        'target': 'conversion',
        'training_rows': training_rows,
        'positive_rows': positive_rows,
        'sklearn_version': sklearn.__version__,
    }, MODEL_PATH)

    print(f'Training rows: {training_rows:,}; conversions: {positive_rows:,} ({positive_rows / training_rows:.3%})')
    print('First five predicted probabilities:', ', '.join(f'{value:.3%}' for value in probabilities))
    print(f'Saved model: {MODEL_PATH.relative_to(PROJECT_ROOT).as_posix()}')


if __name__ == '__main__':
    main()
