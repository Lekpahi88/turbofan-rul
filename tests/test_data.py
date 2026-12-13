from rul.data import COLUMNS, load_split, split_units
from rul.features import FeatureBuilder, last_cycle_rows


def test_load_split_shapes(data_dir):
    train, test, true_rul = load_split(data_dir)
    assert list(train.columns) == [*COLUMNS, "rul"]
    assert train["rul"].max() <= 125
    assert len(true_rul) == test["unit"].nunique()


def test_rul_hits_zero_at_failure(data_dir):
    train, _, _ = load_split(data_dir, cap=None)
    assert (train.groupby("unit")["rul"].min() == 0).all()


def test_split_has_no_unit_overlap(data_dir):
    train, _, _ = load_split(data_dir)
    tr, val = split_units(train)
    assert set(tr["unit"]).isdisjoint(val["unit"])


def test_feature_builder_drops_flat_sensors(data_dir):
    train, _, _ = load_split(data_dir)
    fb = FeatureBuilder().fit(train)
    assert "s_1" not in fb.sensors and "s_2" in fb.sensors
    X = fb.transform(train)
    assert not X[fb.feature_names].isna().any().any()
    assert len(last_cycle_rows(X)) == train["unit"].nunique()
