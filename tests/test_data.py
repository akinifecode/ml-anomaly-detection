
from app import data
from app.config import FEATURES


def test_generate_is_deterministic():
    a = data.generate(500, 0.1, seed=7).frame
    b = data.generate(500, 0.1, seed=7).frame
    assert a.equals(b)


def test_contains_both_classes_and_all_columns():
    ds = data.generate(1000, 0.1, seed=1)
    assert set(FEATURES).issubset(ds.frame.columns)
    assert "label" in ds.frame.columns
    assert ds.y.sum() > 0          # some anomalies
    assert (ds.y == 0).sum() > 0   # some normals
    assert ds.X.shape == (1000, len(FEATURES))


def test_anomaly_fraction_respected():
    ds = data.generate(1000, 0.2, seed=2)
    assert abs(ds.y.mean() - 0.2) < 0.02


def test_anomalies_are_more_extreme_on_average():
    ds = data.generate(2000, 0.15, seed=3)
    normal = ds.frame[ds.frame.label == 0]
    anomaly = ds.frame[ds.frame.label == 1]
    # At least one feature should be clearly elevated in anomalies.
    assert anomaly["latency_ms"].max() > normal["latency_ms"].quantile(0.99)


def test_invalid_fraction_raises():
    try:
        data.generate(100, 1.5, seed=0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
