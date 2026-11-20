import pandas as pd
import pytest

from xhycom.datasets import SOURCES, SWITCHES, plan, source_for_day


@pytest.mark.parametrize("day, name", [
    ("1998-12-31", "GOFS3.1-GLBv0.08-expt_53.X"),
    ("2004-12-31", "GOFS3.1-GLBv0.08-expt_53.X"),
    ("2017-12-31", "GOFS3.1-GLBv0.08-expt_92.9"),
    ("2018-01-01", "GOFS3.1-GLBv0.08-expt_93.0"),
    ("2020-02-18", "GOFS3.1-GLBv0.08-expt_93.0"),
    ("2020-02-19", "GOFS3.1-GLBy0.08-expt_93.0"),
    ("2024-08-09", "GOFS3.1-GLBy0.08-expt_93.0"),
    ("2024-08-10", "ESPC-D-V02"),
    ("2026-11-01", "ESPC-D-V02"),
])
def test_source_for_day(day, name):
    assert source_for_day(day).name == name


def test_every_switch_inside_its_source():
    for d, name in SWITCHES:
        assert SOURCES[name].covers(d)


def test_plan_is_contiguous():
    blocks = plan("2017-12-31", "2024-12-31")
    assert [b[0].name for b in blocks] == ["GOFS3.1-GLBv0.08-expt_92.9", "GOFS3.1-GLBv0.08-expt_93.0",
                                           "GOFS3.1-GLBy0.08-expt_93.0", "ESPC-D-V02"]
    for (_, _, e), (_, s, _) in zip(blocks[:-1], blocks[1:]):
        assert s - e == pd.Timedelta(days=1)


def test_urls():
    assert SOURCES["GOFS3.1-GLBv0.08-expt_53.X"].url("salinity", 1999).endswith("GLBv0.08/expt_53.X/data/1999")
    assert SOURCES["ESPC-D-V02"].url("water_temp", 2025).endswith("ESPC-D-V02/t3z/2025")
    assert SOURCES["GOFS3.1-GLBy0.08-expt_93.0"].url("water_u", 2021).endswith("GLBy0.08/expt_93.0/uv3z/2021")
