#!/usr/bin/env python3
"""Compare day files of the new archive with an older subset of the same dataset on the common grid points.

    python scripts/crosscheck_subset.py NEW_DAY_FILE OLD_DAY_FILE [...pairs]

For the same HYCOM dataset the values on common (time, depth, lat, lon) points must agree exactly
(after unpacking). Prints max |difference| and the number of compared points per variable; exit 1
on any difference or if nothing overlaps.
"""
import sys

import numpy as np
import xarray as xr

VARS = ("surf_el", "water_temp", "salinity", "water_u", "water_v")
bad = 0
args = sys.argv[1:]
for new, old in zip(args[0::2], args[1::2]):
    with xr.open_dataset(new) as a, xr.open_dataset(old) as b:
        b = b.assign_coords(lon=((b.lon + 180) % 360) - 180 if a.lon.max() <= 180 else b.lon % 360)
        a = a.assign_coords(lon=a.lon.round(4), lat=a.lat.round(4))
        b = b.assign_coords(lon=b.lon.round(4), lat=b.lat.round(4))
        print(f"{new} vs {old}: new {dict(a.sizes)} old {dict(b.sizes)}")
        for v in VARS:
            x, y = xr.align(a[v], b[v], join="inner")
            n = int(np.isfinite(x.values).sum())
            same_nan = bool((np.isnan(x.values) == np.isnan(y.values)).all())
            d = float(np.nanmax(np.abs(x.values - y.values))) if n else float("nan")
            ok = n > 0 and same_nan and d == 0.0
            bad += not ok
            print(f"  {v:10s} common {dict(x.sizes)} finite {n} same-NaN {same_nan} max|diff| {d} {'OK' if ok else 'DIFFERENT'}")
sys.exit(1 if bad else 0)
