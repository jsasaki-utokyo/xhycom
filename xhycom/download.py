"""Resumable per-UTC-day HYCOM download by OPeNDAP, with validation and a checksum manifest.

Carried from hycom_dl (estuarine-utokyo/hycom_dl, 2025-08): the OPeNDAP subset of
surf_el / water_temp / salinity / water_u / water_v for a lon-lat box, one file per UTC day with
the 3-hourly records of that day, retries with exponential backoff, a documented-gaps list, and
validation of each file. Changed against hycom_dl: the aggregation is opened ONCE per job (hycom_dl
re-read the whole time axis for every day), the dataset map is corrected and extended to ESPC-D-V02
(``datasets.py``), a day the server does not have is RECORDED in ``MISSING.tsv`` (never filled), the
server's own packing (int16 + scale_factor) is kept, and each file gets a sha256 manifest row.

Layout::

    <root>/<region>/<source>/<YYYY>/hycom_<YYYYMMDD>.nc   one UTC day, time in UTC
    <root>/<region>/<source>/<YYYY>/MANIFEST.tsv          one row per validated file
    <root>/<region>/<source>/<YYYY>/MISSING.tsv           days/records absent on the server

Usage (one stream; run several jobs over different periods instead of many streams)::

    xhycom-download --root $DATA_DIR/HYCOM --region lat33.0-36.5_lon137.5-141.8 \
        --lon 137.5 141.8 --lat 33.0 36.5 --start 1998-12-31 --end 1999-12-31
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .datasets import SOURCES, VARIABLES, Source, plan

MANIFEST_COLUMNS = ("date", "file", "n_time", "hours_utc", "bytes", "sha256", "status", "nan_frac", "sea_points",
                    "note", "written_utc")
TEMPERATURE_NOTE = ("water_temp is the in-situ temperature as served by HYCOM (not converted to potential or "
                    "conservative temperature)")


def log(msg: str) -> None:
    print(f"[{pd.Timestamp.now('UTC'):%Y-%m-%dT%H:%M:%SZ}] {msg}", flush=True)


def parse_time_axis(var: xr.DataArray) -> pd.DatetimeIndex:
    """Decode a HYCOM time axis given in '<unit> since <origin>' (not decoded by xarray, to avoid 'tau')."""
    units = var.attrs.get("units", "")
    unit, _, origin = units.partition(" since ")
    step = {"hours": "h", "hour": "h", "days": "D", "day": "D", "seconds": "s", "minutes": "min"}[unit.strip()]
    t = pd.DatetimeIndex(pd.Timestamp(origin.strip()) + pd.to_timedelta(np.asarray(var.values, float), unit=step))
    # ESPC-D-V02 ssh carries float noise (e.g. 235619.00000000006 h): round to the second so equal instants match
    return t.round("s")


def _bounds_index(coord: np.ndarray, lo: float, hi: float) -> slice:
    idx = np.flatnonzero((coord >= lo - 1e-9) & (coord <= hi + 1e-9))
    if idx.size == 0:
        raise ValueError(f"no grid point in [{lo}, {hi}]")
    if np.any(np.diff(idx) != 1):
        raise ValueError("region crosses the longitude seam; not supported")
    return slice(int(idx[0]), int(idx[-1]) + 1)


class Aggregation:
    """One opened OPeNDAP aggregation (re-opened on failure)."""

    def __init__(self, url: str, lon: tuple[float, float], lat: tuple[float, float]):
        self.url, self.lon, self.lat = url, lon, lat
        self.ds = None
        self.open()

    def open(self, tries: int = 8) -> None:
        for k in range(tries):
            try:
                if self.ds is not None:
                    self.ds.close()
                # "#noprefetch": netCDF-C's DAP2 client otherwise prefetches every small variable on open,
                # including the aggregation's "tau", which the server assembles from every file (minutes per
                # open; measured 2026-11-20: ?tau on GLBy0.08/expt_93.0/ssh/2021 did not answer in 28 s)
                self.ds = xr.open_dataset(self.url + "#noprefetch", decode_times=False, drop_variables=["tau"],
                                          engine="netcdf4")
                break
            except Exception as e:  # noqa: BLE001  (server load: retry with backoff)
                log(f"open {self.url} failed ({e}); retry {k + 1}/{tries}")
                time.sleep(min(15 * 2 ** k, 600))
        else:
            raise RuntimeError(f"cannot open {self.url}")
        ds = self.ds
        self.times = parse_time_axis(ds["time"])
        lon = ds["lon"].values
        lo0, lo1 = self.lon
        if lon.max() > 180 and lo0 < 0:
            lo0, lo1 = lo0 % 360, lo1 % 360
        if lon.max() <= 180 and lo1 > 180:
            lo0, lo1 = ((lo0 + 180) % 360) - 180, ((lo1 + 180) % 360) - 180
        self.isl_lon = _bounds_index(lon, lo0, lo1)
        self.isl_lat = _bounds_index(ds["lat"].values, *self.lat)

    def day_indices(self, day: pd.Timestamp) -> np.ndarray:
        """Indices of the records within [day, day + 1 d), duplicates (same time) dropped (first kept)."""
        m = (self.times >= day) & (self.times < day + pd.Timedelta(days=1))
        idx = np.flatnonzero(m)
        _, first = np.unique(self.times[idx], return_index=True)
        return idx[np.sort(first)]

    def read(self, var: str, idx: np.ndarray, tries: int = 8) -> xr.DataArray:
        """Read one variable on the records idx (one contiguous request, then exact selection)."""
        for k in range(tries):
            try:
                da = self.ds[var]
                sel = {"time": slice(int(idx.min()), int(idx.max()) + 1), "lat": self.isl_lat, "lon": self.isl_lon}
                out = da.isel(sel).load()
                out = out.isel(time=idx - idx.min())
                out = out.assign_coords(time=self.times[idx])
                return out
            except Exception as e:  # noqa: BLE001
                log(f"read {var} {self.url} records {idx.min()}..{idx.max()} failed ({e}); retry {k + 1}/{tries}")
                time.sleep(min(15 * 2 ** k, 600))
                try:
                    self.open()
                except RuntimeError:
                    pass
        raise RuntimeError(f"cannot read {var} from {self.url}")


def _append_tsv(path: Path, columns: tuple, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if f.tell() == 0:
            f.write("\t".join(columns) + "\n")
        f.write("\t".join(str(row.get(c, "")) for c in columns) + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)


def read_tsv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, sep="\t", dtype=str)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def validate_day(path: Path, day: pd.Timestamp) -> tuple[list[str], dict]:
    """Checks of one written day file. Returns (problems, stats)."""
    problems: list[str] = []
    stats: dict = {}
    with xr.open_dataset(path) as ds:
        for v in VARIABLES:
            if v not in ds:
                problems.append(f"missing variable {v}")
        if problems:
            return problems, stats
        t = pd.DatetimeIndex(ds["time"].values)
        stats["n_time"] = len(t)
        stats["hours_utc"] = ",".join(f"{h:02d}" for h in t.hour)
        if len(t) == 0:
            problems.append("no time record")
        if ((t < day) | (t >= day + pd.Timedelta(days=1))).any():
            problems.append("time outside the UTC day")
        if not t.is_monotonic_increasing or t.has_duplicates:
            problems.append("time not strictly increasing")
        if ds.attrs.get("time_zone") != "UTC":
            problems.append("time_zone attribute is not UTC")
        if ds.sizes.get("depth", 0) < 1:
            problems.append("no depth levels")
        nan_frac, sea = {}, {}
        for v in VARIABLES:
            a = ds[v].values
            nan_frac[v] = float(np.isnan(a).mean())
            surf = a if a.ndim == 3 else a[:, 0]
            n_sea = np.isfinite(surf).reshape(surf.shape[0], -1).sum(axis=1)
            sea[v] = int(n_sea.max()) if n_sea.size else 0
            if n_sea.size and n_sea.min() < 0.98 * n_sea.max():
                problems.append(f"{v}: sea-point count varies between records ({n_sea.min()}..{n_sea.max()})")
            if n_sea.size and n_sea.max() == 0:
                problems.append(f"{v}: all NaN")
        lims = {"water_temp": (-3, 40), "salinity": (0, 45), "surf_el": (-5, 5), "water_u": (-5, 5),
                "water_v": (-5, 5)}
        for v, (lo, hi) in lims.items():
            a = ds[v].values
            if np.isfinite(a).any() and (np.nanmin(a) < lo or np.nanmax(a) > hi):
                problems.append(f"{v} outside [{lo}, {hi}]: {np.nanmin(a):.3g}..{np.nanmax(a):.3g}")
        stats["nan_frac"] = ";".join(f"{v}={nan_frac[v]:.4f}" for v in VARIABLES)
        stats["sea_points"] = ";".join(f"{v}={sea[v]}" for v in VARIABLES)
    return problems, stats


def _encoding(src: xr.DataArray) -> dict:
    """Keep the server's packing (int16 + scale/offset) when it has one; compress."""
    enc = {"zlib": True, "complevel": 4}
    e = src.encoding
    if "scale_factor" in e or "add_offset" in e:
        for k in ("dtype", "scale_factor", "add_offset", "_FillValue"):
            if k in e:
                enc[k] = e[k]
        if "_FillValue" not in enc and "missing_value" in e:
            enc["_FillValue"] = e["missing_value"]
    else:
        enc["dtype"] = "float32"
    return enc


class DayWriter:
    def __init__(self, source: Source, region: str, root: Path, lon, lat):
        self.source, self.region, self.root, self.lon, self.lat = source, region, Path(root), lon, lat
        self.aggs: dict[str, Aggregation] = {}

    def year_dir(self, day: pd.Timestamp) -> Path:
        return self.root / self.region / self.source.name / f"{day.year:04d}"

    def agg(self, var: str, year: int) -> Aggregation:
        url = self.source.url(var, year)
        if url not in self.aggs:
            log(f"opening {url}")
            self.aggs[url] = Aggregation(url, self.lon, self.lat)
        return self.aggs[url]

    def done(self, day: pd.Timestamp) -> bool:
        ydir = self.year_dir(day)
        f = ydir / f"hycom_{day:%Y%m%d}.nc"
        if f.exists():
            man = read_tsv(ydir / "MANIFEST.tsv")
            if len(man) and (man["file"] == f.name).any():
                return True
        mis = read_tsv(ydir / "MISSING.tsv")
        return bool(len(mis) and ((mis["date"] == f"{day:%Y-%m-%d}") & (mis["what"] == "day")).any())

    def fetch_day(self, day: pd.Timestamp) -> str:
        """Download + validate one UTC day. Returns 'ok', 'partial', 'missing', 'skip' or raises."""
        day = pd.Timestamp(day).normalize()
        if not self.source.covers(day):
            raise ValueError(f"{self.source.name} does not serve {day:%Y-%m-%d}")
        if self.done(day):
            return "skip"
        ydir = self.year_dir(day)
        ydir.mkdir(parents=True, exist_ok=True)
        # records of the day per variable; the day file holds the times common to all variables
        idx = {v: self.agg(v, day.year).day_indices(day) for v in VARIABLES}
        times = {v: self.agg(v, day.year).times[i] for v, i in idx.items()}
        common = None
        for v in VARIABLES:
            common = times[v] if common is None else common.intersection(times[v])
        common = common.sort_values() if common is not None else pd.DatetimeIndex([])
        # only the 3-hourly records (ESPC ssh may be hourly)
        common = common[(common.hour % 3 == 0) & (common.minute == 0)]
        if len(common) == 0:
            _append_tsv(ydir / "MISSING.tsv", ("date", "what", "detail", "source", "recorded_utc"),
                        {"date": f"{day:%Y-%m-%d}", "what": "day",
                         "detail": "no record on the server time axis: " + ";".join(f"{v}={len(i)}" for v, i in idx.items()),
                         "source": self.source.name, "recorded_utc": f"{pd.Timestamp.now('UTC'):%Y-%m-%dT%H:%MZ}"})
            log(f"{day:%Y-%m-%d} MISSING on the server ({self.source.name})")
            return "missing"
        expected = pd.date_range(day, periods=8, freq="3h")
        absent = expected.difference(common)
        fields = {}
        enc = {}
        for v in VARIABLES:
            a = self.agg(v, day.year)
            sel = idx[v][np.isin(times[v], common)]
            t0 = time.time()
            da = a.read(v, sel)
            log(f"{day:%Y-%m-%d} {v}: {len(sel)} records in {time.time() - t0:.0f} s")
            enc[v] = _encoding(a.ds[v])
            da.attrs = dict(a.ds[v].attrs)
            for k in ("scale_factor", "add_offset", "_FillValue", "missing_value"):
                da.attrs.pop(k, None)
            fields[v] = da
        ds = xr.Dataset(fields)
        ds = ds.drop_vars([c for c in ds.coords if c not in ("time", "depth", "lat", "lon")])
        ds["time"].attrs = {"long_name": "time (UTC)", "standard_name": "time"}
        ds["time"].encoding = {"units": "hours since 2000-01-01 00:00:00", "calendar": "standard", "dtype": "float64"}
        ds.attrs = {
            "title": f"HYCOM {self.source.system} subset, one UTC day",
            "source": self.source.name,
            "system": self.source.system,
            "grid": self.source.grid,
            "opendap_urls": " ".join(sorted({self.source.url(v, day.year) for v in VARIABLES})),
            "time_zone": "UTC",
            "utc_day": f"{day:%Y-%m-%d}",
            "region": self.region,
            "temperature_note": TEMPERATURE_NOTE,
            "history": f"xhycom.download {pd.Timestamp.now('UTC'):%Y-%m-%dT%H:%MZ}",
        }
        out = ydir / f"hycom_{day:%Y%m%d}.nc"
        part = out.with_suffix(".nc.part")
        ds.to_netcdf(part, encoding=enc, format="NETCDF4")
        problems, stats = validate_day(part, day)
        if problems:
            bad = out.with_suffix(".nc.bad")
            part.rename(bad)
            raise RuntimeError(f"{day:%Y-%m-%d} failed validation: {'; '.join(problems)} (kept as {bad.name})")
        part.rename(out)
        if len(absent):  # recorded only once the file is in place, so a retried day is not listed twice
            _append_tsv(ydir / "MISSING.tsv", ("date", "what", "detail", "source", "recorded_utc"),
                        {"date": f"{day:%Y-%m-%d}", "what": "records",
                         "detail": "absent UTC hours " + ",".join(f"{t:%H}" for t in absent),
                         "source": self.source.name, "recorded_utc": f"{pd.Timestamp.now('UTC'):%Y-%m-%dT%H:%MZ}"})
        status = "ok" if len(absent) == 0 else "partial"
        _append_tsv(ydir / "MANIFEST.tsv", MANIFEST_COLUMNS,
                    {"date": f"{day:%Y-%m-%d}", "file": out.name, "bytes": out.stat().st_size, "sha256": sha256(out),
                     "status": status, "note": "" if not len(absent) else f"absent hours {','.join(f'{t:%H}' for t in absent)}",
                     "written_utc": f"{pd.Timestamp.now('UTC'):%Y-%m-%dT%H:%MZ}", **stats})
        log(f"{day:%Y-%m-%d} {status} {stats['n_time']} records, {out.stat().st_size / 1e6:.1f} MB")
        return status


def run(root, region, lon, lat, start, end, source_name=None, stop_after_failures=20) -> int:
    blocks = ([(SOURCES[source_name], pd.Timestamp(start), pd.Timestamp(end))] if source_name
              else plan(start, end))
    failures = []
    counts: dict[str, int] = {}
    for src, d0, d1 in blocks:
        log(f"block {src.name}: {d0:%Y-%m-%d} .. {d1:%Y-%m-%d}")
        w = DayWriter(src, region, root, lon, lat)
        for day in pd.date_range(d0, d1, freq="D"):
            try:
                st = w.fetch_day(day)
            except Exception as e:  # noqa: BLE001  (record, continue; rerun resumes)
                log(f"{day:%Y-%m-%d} FAILED: {e}")
                failures.append(f"{day:%Y-%m-%d}")
                st = "failed"
                if len(failures) >= stop_after_failures:
                    log(f"stopping after {len(failures)} failures")
                    break
            counts[st] = counts.get(st, 0) + 1
        if len(failures) >= stop_after_failures:
            break
    log(f"summary: {counts}; failed days: {failures}")
    return 0 if not failures else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None, help="archive root (default $DATA_DIR/HYCOM)")
    p.add_argument("--region", required=True, help="region directory name")
    p.add_argument("--lon", type=float, nargs=2, required=True)
    p.add_argument("--lat", type=float, nargs=2, required=True)
    p.add_argument("--start", required=True, help="first UTC day YYYY-MM-DD")
    p.add_argument("--end", required=True, help="last UTC day YYYY-MM-DD (inclusive)")
    p.add_argument("--source", choices=sorted(SOURCES), default=None,
                   help="force one source (default: the dataset map in xhycom.datasets)")
    p.add_argument("--stop-after-failures", type=int, default=20)
    a = p.parse_args(argv)
    root = a.root
    if root is None:
        if not os.environ.get("DATA_DIR"):
            sys.exit("DATA_DIR is not set and --root not given")
        root = Path(os.environ["DATA_DIR"]) / "HYCOM"
    return run(root, a.region, tuple(a.lon), tuple(a.lat), a.start, a.end, a.source, a.stop_after_failures)


if __name__ == "__main__":
    sys.exit(main())
