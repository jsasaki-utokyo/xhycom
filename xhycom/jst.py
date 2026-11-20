"""Assemble a JST window (e.g. a JST calendar year) from the per-UTC-day HYCOM archive.

HYCOM is UTC, and the archive stays UTC (attribute ``time_zone = "UTC"``). A JST year Y runs
from 00:00 JST 1 Jan Y = (Y-1)-12-31 15:00 UTC to 00:00 JST 1 Jan Y+1 = Y-12-31 15:00 UTC; the
end point is included by default, because the TB-FVCOM run window is the JST year with the
year-end instant shared by Y and Y+1. The UTC days needed are therefore (Y-1)-12-31 .. Y-12-31.

A window that crosses a source switch (e.g. JST 2020 crosses the 2020-02-19 GLBv -> GLBy grid
change) is returned as one segment per source; the grids differ and are not merged here.
Days absent from the archive are reported, never filled.

Command line::

    xhycom-jst --region-dir $DATA_DIR/HYCOM/lat33.0-36.5_lon137.5-141.8 --year 2021 --out-dir OUT
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import xarray as xr

from .datasets import SOURCES, source_for_day

JST_OFFSET = pd.Timedelta(hours=9)


def jst_to_utc(t) -> pd.Timestamp:
    """A naive JST timestamp -> the naive UTC timestamp."""
    return pd.Timestamp(t) - JST_OFFSET


def jst_year_window(year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(start, end) of JST year ``year`` in UTC: ((Y-1)-12-31 15:00, Y-12-31 15:00)."""
    return jst_to_utc(f"{year:04d}-01-01 00:00"), jst_to_utc(f"{year + 1:04d}-01-01 00:00")


def utc_days(start_utc, end_utc) -> pd.DatetimeIndex:
    """The UTC days touched by [start_utc, end_utc]."""
    return pd.date_range(pd.Timestamp(start_utc).normalize(), pd.Timestamp(end_utc).normalize(), freq="D")


@dataclass
class Window:
    start_utc: pd.Timestamp
    end_utc: pd.Timestamp
    segments: list = field(default_factory=list)  # [(source name, xr.Dataset)]
    missing_days: list = field(default_factory=list)  # UTC days with no file
    files: list = field(default_factory=list)

    @property
    def n_time(self) -> int:
        return sum(ds.sizes["time"] for _, ds in self.segments)


def day_file(region_dir: Path, day: pd.Timestamp, source: str | None = None) -> Path:
    src = source or source_for_day(day).name
    return Path(region_dir) / src / f"{day.year:04d}" / f"hycom_{day:%Y%m%d}.nc"


def open_window(region_dir, start_utc, end_utc, include_end: bool = True, sources: dict | None = None) -> Window:
    """Open the archive over [start_utc, end_utc] (UTC, naive), one segment per source.

    ``sources`` optionally overrides the default map for given days: {Timestamp(day): source name}.
    """
    start_utc, end_utc = pd.Timestamp(start_utc), pd.Timestamp(end_utc)
    w = Window(start_utc, end_utc)
    by_source: dict[str, list[Path]] = {}
    order: list[str] = []
    for day in utc_days(start_utc, end_utc):
        src = (sources or {}).get(day) or source_for_day(day).name
        f = day_file(region_dir, day, src)
        if not f.exists():
            w.missing_days.append(day)
            continue
        if src not in by_source:
            by_source[src] = []
            order.append(src)
        by_source[src].append(f)
        w.files.append(f)
    for src in order:
        ds = xr.open_mfdataset(by_source[src], combine="nested", concat_dim="time", data_vars="minimal",
                               coords="minimal", compat="override", join="exact")
        t = pd.DatetimeIndex(ds["time"].values)
        keep = (t >= start_utc) & ((t <= end_utc) if include_end else (t < end_utc))
        ds = ds.isel(time=keep.nonzero()[0])
        if ds.sizes["time"] == 0:
            continue
        ds.attrs = {k: v for k, v in ds.attrs.items() if k not in ("utc_day", "history")}
        ds.attrs.update({"time_zone": "UTC", "source": src, "system": SOURCES[src].system,
                         "window_start_utc": f"{start_utc:%Y-%m-%dT%H:%M}Z",
                         "window_end_utc": f"{end_utc:%Y-%m-%dT%H:%M}Z" + (" (included)" if include_end else
                                                                            " (excluded)")})
        w.segments.append((src, ds))
    return w


def open_jst_year(region_dir, year: int, include_end: bool = True, sources: dict | None = None) -> Window:
    """The JST calendar year ``year``: UTC (Y-1)-12-31 15:00 .. Y-12-31 15:00."""
    w = open_window(region_dir, *jst_year_window(year), include_end=include_end, sources=sources)
    for _, ds in w.segments:
        ds.attrs["jst_year"] = year
        ds.attrs["jst_note"] = (f"JST year {year} = 00:00 JST 1 Jan {year} .. 00:00 JST 1 Jan {year + 1}; "
                                "time values are UTC")
    return w


def write_window(w: Window, out_dir, stem: str) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for src, ds in w.segments:
        p = out_dir / (f"{stem}.nc" if len(w.segments) == 1 else f"{stem}_{src}.nc")
        ds.attrs["missing_utc_days"] = ",".join(f"{d:%Y-%m-%d}" for d in w.missing_days) or "none"
        enc = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars}
        ds.to_netcdf(p, encoding=enc)
        paths.append(p)
    return paths


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--region-dir", required=True)
    p.add_argument("--year", type=int, help="JST calendar year")
    p.add_argument("--start-jst", help="window start, JST (alternative to --year)")
    p.add_argument("--end-jst", help="window end, JST")
    p.add_argument("--exclude-end", action="store_true", help="exclude the end instant")
    p.add_argument("--out-dir", help="write one file per source segment here; otherwise only report")
    a = p.parse_args(argv)
    if a.year is not None:
        w = open_jst_year(a.region_dir, a.year, include_end=not a.exclude_end)
        stem = f"hycom_jst{a.year}"
    elif a.start_jst and a.end_jst:
        w = open_window(a.region_dir, jst_to_utc(a.start_jst), jst_to_utc(a.end_jst), include_end=not a.exclude_end)
        stem = f"hycom_jst{pd.Timestamp(a.start_jst):%Y%m%d%H}_{pd.Timestamp(a.end_jst):%Y%m%d%H}"
    else:
        p.error("give --year or --start-jst and --end-jst")
    print(f"window UTC {w.start_utc} .. {w.end_utc}; {len(w.files)} day files; {w.n_time} records")
    for src, ds in w.segments:
        t = pd.DatetimeIndex(ds["time"].values)
        print(f"  {src}: {t[0]} .. {t[-1]} UTC, {len(t)} records")
    print(f"  missing UTC days: {[f'{d:%Y-%m-%d}' for d in w.missing_days] or 'none'}")
    if a.out_dir:
        for path in write_window(w, a.out_dir, stem):
            print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
