# xhycom

HYCOM ocean data for regional models: a resumable per-UTC-day OPeNDAP download of GOFS 3.1
(reanalysis and analysis) and ESPC-D-V02, validation and checksums, a JST-window assembly, and
the original plotting helpers (`xhycom/utils.py`, 2020).

The download code carries the working logic of `hycom_dl` (estuarine-utokyo/hycom_dl, 2025-08:
dataset selection by date, documented gaps, retries, validation), corrected and extended; `hycom_dl`
is not developed further.

## Install

```bash
mamba env create -f environment.yml      # conda-forge only
conda activate xhycom
pip install -e . --no-deps
python -m pytest tests
```

On GENKAI: `pjsub jobs/setup_env.sh` (creates/updates the env and runs the tests).

## Dataset map (UTC days; `xhycom/datasets.py`)

| first UTC day | source (directory tag) | OPeNDAP aggregation | grid |
|---|---|---|---|
| 1994-01-01 | `GOFS3.1-GLBv0.08-expt_53.X` (reanalysis) | `GLBv0.08/expt_53.X/data/<year>` | GLBv0.08 |
| 2016-01-01 | `GOFS3.1-GLBv0.08-expt_56.3` | `GLBv0.08/expt_56.3` | GLBv0.08 |
| 2016-05-01 | `GOFS3.1-GLBv0.08-expt_57.2` | `GLBv0.08/expt_57.2` | GLBv0.08 |
| 2017-02-01 | `GOFS3.1-GLBv0.08-expt_92.8` | `GLBv0.08/expt_92.8` | GLBv0.08 |
| 2017-06-01 | `GOFS3.1-GLBv0.08-expt_57.7` | `GLBv0.08/expt_57.7` | GLBv0.08 |
| 2017-10-01 | `GOFS3.1-GLBv0.08-expt_92.9` | `GLBv0.08/expt_92.9` | GLBv0.08 |
| 2018-01-01 | `GOFS3.1-GLBv0.08-expt_93.0` | `GLBv0.08/expt_93.0` | GLBv0.08 |
| 2020-02-19 | `GOFS3.1-GLBy0.08-expt_93.0` | `GLBy0.08/expt_93.0/{ssh,ts3z,uv3z}/<year>` | GLBy0.08 |
| 2024-08-10 | `ESPC-D-V02` | `ESPC-D-V02/{ssh,t3z,s3z,u3z,v3z}/<year>` | ESPC |

Ranges checked against the THREDDS catalogs on 2026-11-20 (see the module docstring). hycom_dl had
`expt_92.9` running to 2018-03-20 and `expt_93.0` starting in April 2018; the catalogs say
2017-12-31 and 2018-01-01. Overlaps: GLBy0.08 starts 2018-12-04, but GLBv0.08 is kept until the
2020-02-19 grid change (as hycom_dl did); ESPC-D-V02 is used from its first day, 2024-08-10, although
GOFS 3.1 runs to 2024-09-04 (`--source` downloads the other side of an overlap when wanted).

## Download

```bash
xhycom-download --root $DATA_DIR/HYCOM --region lat33.0-36.5_lon137.5-141.8 \
    --lon 137.5 141.8 --lat 33.0 36.5 --start 1998-12-31 --end 1999-12-31
```

* One file per UTC day, `<root>/<region>/<source>/<YYYY>/hycom_<YYYYMMDD>.nc`, with the 3-hourly
  records (00..21 UTC) of surf_el, water_temp, salinity, water_u, water_v on all depth levels; the
  server's packing (int16 + scale_factor) is kept; global attribute `time_zone = "UTC"`.
* `water_temp` is HYCOM's in-situ temperature, kept as served (attribute `temperature_note`).
* Each file is validated (variables, times inside the day and increasing, sea-point count constant
  between records, value ranges) before it is renamed into place; a row with sha256, record hours and
  NaN fractions goes to `MANIFEST.tsv` in the year directory.
* A day without any record on the server, and absent 3-hourly records of a day, are written to
  `MISSING.tsv` (never filled). A day that fails after retries is reported and retried by the next run.
* Rerunning the same command resumes. Use one stream per job and a few jobs over different periods
  (the servers throttle; a JAMSTEC server once blocked GENKAI after ~190 concurrent connections).
* GENKAI batch wrapper: `pjsub -x XH_START=...,XH_END=... jobs/download.sh` (1 core).

**Speed (measured 2026-11-20 from GENKAI compute nodes, region 54 x 44 / 54 x 88 points, all 40 levels).** The
server's cost grows with levels x records, not with the box: per UTC day (5 variables, 8 records) about 0.5 min for
GLBv0.08 expt_93.0, 6-8 min for the expt_53.X reanalysis, 6 min for ESPC-D-V02, and 26-32 min for GLBy0.08
expt_93.0 (about 2.5 s per level and record). Aggregations are opened with `#noprefetch`: netCDF-C otherwise
prefetches the aggregation's `tau` variable, which the server assembles from every file (minutes per open).

`xhycom-inventory --region-dir <root>/<region> [--verify]` summarises files, partial and missing days
and size per source and year; `--verify` re-hashes against the manifest.

## JST windows (`xhycom/jst.py`)

The archive stays in UTC. A JST year Y = 00:00 JST 1 Jan Y .. 00:00 JST 1 Jan Y+1 =
(Y-1)-12-31 15:00 UTC .. Y-12-31 15:00 UTC, so the UTC days (Y-1)-12-31 .. Y-12-31 are needed (the
downloads start on 31 December of the year before each block for this reason).

```python
from xhycom.jst import open_jst_year
w = open_jst_year("$DATA_DIR/HYCOM/lat33.0-36.5_lon137.5-141.8", 2021)
for source, ds in w.segments:   # one segment per source (grids differ across a switch)
    ...
w.missing_days                  # UTC days without a file (reported, not filled)
```

or `xhycom-jst --region-dir ... --year 2021 [--out-dir OUT]` (also `--start-jst/--end-jst`). The end
instant is included by default (`--exclude-end` to drop it). Tests: `tests/test_jst.py`.
