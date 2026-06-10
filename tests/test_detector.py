import numpy as np

from app import data
from app.config import FEATURES
from app.detector import AnomalyDetector, ZScoreDetector


def _fit_detector(seed=42):
    ds = data.generate(1500, 0.1, seed=seed)
    det = AnomalyDetector(contamination=0.1, random_state=seed).fit(ds.X)
    return det, ds


def test_predict_shapes_and_values():
    det, ds = _fit_detector()
    preds = det.predict(ds.X)
    assert preds.shape == (len(ds.X),)
    assert set(np.unique(preds)).issubset({0, 1})


def test_anomalies_score_higher_than_normals():
    det, ds = _fit_detector()
    scores = det.anomaly_scores(ds.X)
    mean_anom = scores[ds.y == 1].mean()
    mean_normal = scores[ds.y == 0].mean()
    assert mean_anom > mean_normal


def test_detect_returns_explanations():
    det, ds = _fit_detector()
    results = det.detect(ds.X[:5])
    assert len(results) == 5
    for r in results:
        assert set(r.zscores) == set(FEATURES)
        assert isinstance(r.is_anomaly, bool)


def test_save_load_round_trip(tmp_path):
    det, ds = _fit_detector()
    path = tmp_path / "model.joblib"
    det.save(path)

    loaded = AnomalyDetector.load(path)
    assert np.array_equal(loaded.predict(ds.X), det.predict(ds.X))


def test_zscore_detector_flags_extremes():
    ds = data.generate(1000, 0.0, seed=5)  # all normal -> fit baseline
    z = ZScoreDetector(threshold=3.0).fit(ds.X)
    extreme = np.array([[99.0, 99.0, 2000.0, 0.9]])
    assert z.predict(extreme)[0] == 1


def test_unfitted_detector_raises():
    try:
        AnomalyDetector().predict(np.zeros((1, 4)))
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")
