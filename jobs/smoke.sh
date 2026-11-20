#!/bin/bash
#PJM -L rscgrp=a-batch
#PJM -L vnode=1
#PJM -L vnode-core=2
#PJM -L elapse=03:00:00
#PJM -N xhycom_smoke
#PJM -j
#PJM -X
# Smoke test: 2 UTC days of each system into scratch/smoke (not the archive), timed, then
# inventory, a JST-window report and an exact cross-check against the old hycom_dl subset.
set -uo pipefail
: "${DATA_DIR:?DATA_DIR is not set}"
cd "${HOME}/Github/xhycom"
export OMP_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE
export NCRCENV_RC="${HOME}/Github/xhycom/jobs/ncrc"   # request time-outs (see jobs/ncrc)
PY="${HOME}/mambaforge/envs/xhycom/bin/python"
ROOT="${XH_SMOKE_ROOT:-${HOME}/Github/xhycom/scratch/smoke}"
REG=lat33.0-36.5_lon137.5-141.8
dl() { local t0=$SECONDS
  "$PY" -m xhycom.download --root "$ROOT" --region $REG --lon 137.5 141.8 --lat 33.0 36.5 --start "$1" --end "$2" ${3:+--source $3}
  echo "TIMING $1..$2 ${3:-map}: $((SECONDS - t0)) s"; }
[[ -n "${XH_SMOKE_SKIP_REAN:-}" ]] || dl 1998-12-31 1999-01-01                # GOFS 3.1 reanalysis, across the per-year aggregation boundary
dl 2019-07-01 2019-07-02                # GOFS 3.1 analysis GLBv0.08 expt_93.0 (overlap with the old subset)
dl 2021-07-01 2021-07-01                # GOFS 3.1 analysis GLBy0.08 expt_93.0 (overlap with the old subset)
dl 2025-07-01 2025-07-02                # ESPC-D-V02
dl 2024-08-10 2024-08-10 GOFS3.1-GLBy0.08-expt_93.0   # the switch overlap, GOFS side
dl 2024-08-10 2024-08-10                # the switch overlap, ESPC side
"$PY" -m xhycom.inventory --region-dir "$ROOT/$REG" --verify
[[ -n "${XH_SMOKE_SKIP_REAN:-}" ]] || "$PY" -m xhycom.jst --region-dir "$ROOT/$REG" --start-jst "1999-01-01 00:00" --end-jst "1999-01-02 00:00"
OLD="${DATA_DIR}/HYCOM/lat34-36_lon139-141"
"$PY" scripts/crosscheck_subset.py \
  "$ROOT/$REG/GOFS3.1-GLBv0.08-expt_93.0/2019/hycom_20190701.nc" "$OLD/2019/hycom_20190701.nc" \
  "$ROOT/$REG/GOFS3.1-GLBv0.08-expt_93.0/2019/hycom_20190702.nc" "$OLD/2019/hycom_20190702.nc" \
  "$ROOT/$REG/GOFS3.1-GLBy0.08-expt_93.0/2021/hycom_20210701.nc" "$OLD/2021/hycom_20210701.nc"
echo "crosscheck exit $?"
for f in $(ls "$ROOT/$REG"/*/*/hycom_*.nc); do
  echo "== $f"; "$PY" - "$f" <<'PYEOF'
import sys, numpy as np, pandas as pd, xarray as xr
ds = xr.open_dataset(sys.argv[1])
print(" times", [str(t)[:16] for t in ds.time.values], "tz", ds.attrs.get("time_zone"))
print(" lon", float(ds.lon[0]), float(ds.lon[-1]), ds.sizes["lon"], "lat", float(ds.lat[0]), float(ds.lat[-1]), ds.sizes["lat"],
      "depth", ds.sizes["depth"], float(ds.depth[-1]))
for v in ds.data_vars:
    a = ds[v].values
    print(f"  {v:10s} min {np.nanmin(a):8.3f} max {np.nanmax(a):8.3f} nan {np.isnan(a).mean():.3f} enc {ds[v].encoding.get('dtype')}")
PYEOF
done
du -sh "$ROOT/$REG"/*
