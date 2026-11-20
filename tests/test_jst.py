"""JST-year assembly on a synthetic archive with the layout written by xhycom.download."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from xhycom.datasets import source_for_day
from xhycom.download import validate_day
from xhycom.jst import jst_year_window, open_jst_year, write_window

REGION = "lat0-1_lon0-1"


def _day(root, day, n_lat=3, n_lon=4, hours=range(0, 24, 3)):
    day = pd.Timestamp(day)
    src = source_for_day(day).name
    t = pd.DatetimeIndex([day + pd.Timedelta(hours=h) for h in hours])
    shp3 = (len(t), 2, n_lat, n_lon)
    rng = np.random.default_rng(int(day.strftime("%Y%m%d")))
    ds = xr.Dataset(
        {"surf_el": (("time", "lat", "lon"), rng.normal(0, 0.1, shp3[:1] + shp3[2:]).astype("f4")),
         "water_temp": (("time", "depth", "lat", "lon"), rng.uniform(5, 25, shp3).astype("f4")),
         "salinity": (("time", "depth", "lat", "lon"), rng.uniform(33, 35, shp3).astype("f4")),
         "water_u": (("time", "depth", "lat", "lon"), rng.normal(0, 0.2, shp3).astype("f4")),
         "water_v": (("time", "depth", "lat", "lon"), rng.normal(0, 0.2, shp3).astype("f4"))},
        coords={"time": t, "depth": [0.0, 2.0], "lat": np.linspace(0, 1, n_lat), "lon": np.linspace(0, 1, n_lon)},
        attrs={"time_zone": "UTC", "source": src, "utc_day": f"{day:%Y-%m-%d}"})
    p = root / REGION / src / f"{day.year:04d}" / f"hycom_{day:%Y%m%d}.nc"
    p.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(p)
    return p


@pytest.fixture
def archive(tmp_path):
    for d in pd.date_range("2020-12-30", "2022-01-01", freq="D"):
        _day(tmp_path, d)
    return tmp_path


def test_window_bounds():
    assert jst_year_window(1999) == (pd.Timestamp("1998-12-31 15:00"), pd.Timestamp("1999-12-31 15:00"))
    assert jst_year_window(2021) == (pd.Timestamp("2020-12-31 15:00"), pd.Timestamp("2021-12-31 15:00"))


def test_jst_year_complete(archive, tmp_path):
    w = open_jst_year(archive / REGION, 2021)
    assert len(w.segments) == 1 and not w.missing_days
    src, ds = w.segments[0]
    t = pd.DatetimeIndex(ds["time"].values)
    assert t[0] == pd.Timestamp("2020-12-31 15:00")  # 00:00 JST 1 Jan 2021
    assert t[-1] == pd.Timestamp("2021-12-31 15:00")  # 00:00 JST 1 Jan 2022, included
    assert len(t) == 365 * 8 + 1
    assert (np.diff(t.values) == np.timedelta64(3, "h")).all()
    assert ds.attrs["time_zone"] == "UTC"
    # exclusive end drops only the end instant
    w2 = open_jst_year(archive / REGION, 2021, include_end=False)
    assert pd.Timestamp(w2.segments[0][1]["time"].values[-1]) == pd.Timestamp("2021-12-31 12:00")
    out = write_window(w, tmp_path / "out", "hycom_jst2021")
    with xr.open_dataset(out[0]) as r:
        assert r.attrs["time_zone"] == "UTC" and r.attrs["jst_year"] == 2021
        assert r.sizes["time"] == 365 * 8 + 1


def test_missing_day_reported_not_filled(archive):
    (archive / REGION / source_for_day("2021-06-01").name / "2021" / "hycom_20210601.nc").unlink()
    w = open_jst_year(archive / REGION, 2021)
    assert w.missing_days == [pd.Timestamp("2021-06-01")]
    t = pd.DatetimeIndex(w.segments[0][1]["time"].values)
    assert len(t) == 364 * 8 + 1
    assert not ((t >= "2021-06-01") & (t < "2021-06-02")).any()


def test_jst_year_across_source_switch(tmp_path):
    # JST 2018 starts on UTC 2017-12-31, served by expt_92.9; 2018 itself by expt_93.0
    for d in pd.date_range("2017-12-31", "2018-12-31", freq="D"):
        _day(tmp_path, d)
    w = open_jst_year(tmp_path / REGION, 2018)
    names = [s for s, _ in w.segments]
    assert names == ["GOFS3.1-GLBv0.08-expt_92.9", "GOFS3.1-GLBv0.08-expt_93.0"]
    t0 = pd.DatetimeIndex(w.segments[0][1]["time"].values)
    t1 = pd.DatetimeIndex(w.segments[1][1]["time"].values)
    assert t0[0] == pd.Timestamp("2017-12-31 15:00") and len(t0) == 3
    assert t1[0] == pd.Timestamp("2018-01-01 00:00") and t1[-1] == pd.Timestamp("2018-12-31 15:00")
    assert w.n_time == 365 * 8 + 1


def test_validate_day(tmp_path):
    p = _day(tmp_path, "2021-03-01")
    problems, stats = validate_day(p, pd.Timestamp("2021-03-01"))
    assert problems == [] and stats["n_time"] == 8
    p2 = _day(tmp_path, "2021-03-02", hours=[0, 3, 27])  # a record outside the day
    problems, _ = validate_day(p2, pd.Timestamp("2021-03-02"))
    assert any("outside the UTC day" in q for q in problems)
