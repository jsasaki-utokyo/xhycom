"""HYCOM dataset map: which THREDDS aggregation serves which UTC day.

The date ranges were taken from hycom_dl (estuarine-utokyo/hycom_dl, 2025-08) and then checked
against the catalogs at https://tds.hycom.org/thredds/ on 2026-11-20. Two of hycom_dl's
switch dates were wrong against the catalogs and are corrected here:

* GLBv0.08/expt_92.9 ends 2017-12-31 (hycom_dl: 2018-03-20) and GLBv0.08/expt_93.0 starts
  2018-01-01 (hycom_dl: April 2018) -- this is why hycom_dl's 2018 download failed.

Catalog statements (2026-11-20):

==========================  =====================================================
GLBv0.08/expt_53.X          reanalysis, per-year aggregations data/1994 .. data/2015
GLBv0.08/expt_56.3          Jul-01-2014 to Apr-30-2016
GLBv0.08/expt_57.2          May-01-2016 to Jan-31-2017
GLBv0.08/expt_92.8          Feb-01-2017 to May-31-2017
GLBv0.08/expt_57.7          Jun-01-2017 to Sep-30-2017
GLBv0.08/expt_92.9          Oct-01-2017 to Dec-31-2017
GLBv0.08/expt_93.0          Jan-01-2018 to Feb-18-2020
GLBy0.08/expt_93.0          Dec-04-2018 to Sep-04-2024 (per-year ssh, ts3z, uv3z)
ESPC-D-V02                  Aug-10-2024 to present (per-year ssh, t3z, s3z, u3z, v3z)
==========================  =====================================================

Overlaps and the choice made (one source per UTC day):

* 2018-12-04 .. 2020-02-18: GLBv0.08 (hycom_dl's choice; the existing
  ``$DATA_DIR/HYCOM/lat34-36_lon139-141`` subset is GLBv for 2019, so the overlap can be
  cross-checked value for value). GLBy0.08 from 2020-02-19 (the "grid change").
* 2024-08-10 .. 2024-09-04: ESPC-D-V02 from its first day, 2024-08-10 (the system HYCOM
  continues; GOFS 3.1 is frozen). The GOFS 3.1 days of the overlap can be downloaded as well
  (``--source GOFS3.1-GLBy0.08-expt_93.0``) to quantify the switch.

All HYCOM times are UTC.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

THREDDS = "https://tds.hycom.org/thredds/dodsC"

# output variable name -> description; all sources are renamed to these
VARIABLES = ("surf_el", "water_temp", "salinity", "water_u", "water_v")


@dataclass(frozen=True)
class Source:
    """One HYCOM aggregation family.

    ``urls`` maps each output variable to an OPeNDAP path template (``{year}`` is the UTC year
    of the day requested). Several variables may share one path.
    """

    name: str  # directory tag under the region directory
    system: str
    start: pd.Timestamp  # first UTC day served (inclusive)
    end: pd.Timestamp | None  # last UTC day served (inclusive); None = open (operational)
    urls: dict = field(default_factory=dict)
    grid: str = ""
    note: str = ""

    def url(self, var: str, year: int) -> str:
        return f"{THREDDS}/{self.urls[var].format(year=year)}"

    def covers(self, day: pd.Timestamp) -> bool:
        day = pd.Timestamp(day).normalize()
        return day >= self.start and (self.end is None or day <= self.end)


def _all(path: str) -> dict:
    return {v: path for v in VARIABLES}


_T = pd.Timestamp
SOURCES: dict[str, Source] = {
    s.name: s
    for s in (
        Source("GOFS3.1-GLBv0.08-expt_53.X", "GOFS 3.1 reanalysis", _T("1994-01-01"), _T("2015-12-31"),
               _all("GLBv0.08/expt_53.X/data/{year}"), "GLBv0.08",
               "documented missing days (HYCOM FAQ 471); temperature is in-situ"),
        Source("GOFS3.1-GLBv0.08-expt_56.3", "GOFS 3.1 analysis", _T("2014-07-01"), _T("2016-04-30"),
               _all("GLBv0.08/expt_56.3"), "GLBv0.08"),
        Source("GOFS3.1-GLBv0.08-expt_57.2", "GOFS 3.1 analysis", _T("2016-05-01"), _T("2017-01-31"),
               _all("GLBv0.08/expt_57.2"), "GLBv0.08"),
        Source("GOFS3.1-GLBv0.08-expt_92.8", "GOFS 3.1 analysis", _T("2017-02-01"), _T("2017-05-31"),
               _all("GLBv0.08/expt_92.8"), "GLBv0.08"),
        Source("GOFS3.1-GLBv0.08-expt_57.7", "GOFS 3.1 analysis", _T("2017-06-01"), _T("2017-09-30"),
               _all("GLBv0.08/expt_57.7"), "GLBv0.08"),
        Source("GOFS3.1-GLBv0.08-expt_92.9", "GOFS 3.1 analysis", _T("2017-10-01"), _T("2017-12-31"),
               _all("GLBv0.08/expt_92.9"), "GLBv0.08"),
        Source("GOFS3.1-GLBv0.08-expt_93.0", "GOFS 3.1 analysis", _T("2018-01-01"), _T("2020-02-18"),
               _all("GLBv0.08/expt_93.0"), "GLBv0.08"),
        Source("GOFS3.1-GLBy0.08-expt_93.0", "GOFS 3.1 analysis", _T("2018-12-04"), _T("2024-09-04"),
               {"surf_el": "GLBy0.08/expt_93.0/ssh/{year}",
                "water_temp": "GLBy0.08/expt_93.0/ts3z/{year}",
                "salinity": "GLBy0.08/expt_93.0/ts3z/{year}",
                "water_u": "GLBy0.08/expt_93.0/uv3z/{year}",
                "water_v": "GLBy0.08/expt_93.0/uv3z/{year}"}, "GLBy0.08"),
        Source("ESPC-D-V02", "ESPC-D-V02 analysis", _T("2024-08-10"), None,
               {"surf_el": "ESPC-D-V02/ssh/{year}",
                "water_temp": "ESPC-D-V02/t3z/{year}",
                "salinity": "ESPC-D-V02/s3z/{year}",
                "water_u": "ESPC-D-V02/u3z/{year}",
                "water_v": "ESPC-D-V02/v3z/{year}"}, "ESPC 1/12.5 deg"),
    )
}

# The default choice: (first UTC day, source name), in order. A day uses the last entry whose
# first day is <= the day. Reanalysis up to 2015; analysis from 2016 (2014-07..2015 overlap: the
# reanalysis is the consistent product); GLBv until the 2020-02-19 grid change; ESPC from its start.
SWITCHES: tuple[tuple[pd.Timestamp, str], ...] = (
    (_T("1994-01-01"), "GOFS3.1-GLBv0.08-expt_53.X"),
    (_T("2016-01-01"), "GOFS3.1-GLBv0.08-expt_56.3"),
    (_T("2016-05-01"), "GOFS3.1-GLBv0.08-expt_57.2"),
    (_T("2017-02-01"), "GOFS3.1-GLBv0.08-expt_92.8"),
    (_T("2017-06-01"), "GOFS3.1-GLBv0.08-expt_57.7"),
    (_T("2017-10-01"), "GOFS3.1-GLBv0.08-expt_92.9"),
    (_T("2018-01-01"), "GOFS3.1-GLBv0.08-expt_93.0"),
    (_T("2020-02-19"), "GOFS3.1-GLBy0.08-expt_93.0"),
    (_T("2024-08-10"), "ESPC-D-V02"),
)


def source_for_day(day) -> Source:
    """The default source for one UTC day (see SWITCHES)."""
    day = pd.Timestamp(day).normalize()
    if day < SWITCHES[0][0]:
        raise ValueError(f"no HYCOM GOFS 3.1 / ESPC source before {SWITCHES[0][0]:%Y-%m-%d}: {day:%Y-%m-%d}")
    name = [n for d, n in SWITCHES if d <= day][-1]
    src = SOURCES[name]
    assert src.covers(day), (day, name)
    return src


def plan(first_day, last_day) -> list[tuple[Source, pd.Timestamp, pd.Timestamp]]:
    """Split a UTC day range into (source, first day, last day) blocks by the default map."""
    days = pd.date_range(pd.Timestamp(first_day).normalize(), pd.Timestamp(last_day).normalize(), freq="D")
    out: list[list] = []
    for d in days:
        s = source_for_day(d)
        if out and out[-1][0].name == s.name:
            out[-1][2] = d
        else:
            out.append([s, d, d])
    return [tuple(b) for b in out]
