#!/usr/bin/env python3
"""Print times (UTC hours), grid, value ranges, NaN fractions and packing of HYCOM day files.

    python scripts/peek_day.py FILE [FILE ...]
"""
import sys

import numpy as np
import xarray as xr

for f in sys.argv[1:]:
    with xr.open_dataset(f) as ds:
        print(f.split("/")[-1], "time_zone", ds.attrs.get("time_zone"), "hours", [str(t)[11:13] for t in ds.time.values],
              dict(ds.sizes), "lon", round(float(ds.lon[0]), 3), round(float(ds.lon[-1]), 3),
              "lat", round(float(ds.lat[0]), 3), round(float(ds.lat[-1]), 3), "maxdepth", float(ds.depth[-1]))
        for v in ds.data_vars:
            a = ds[v].values
            print(f"  {v:10s} min {np.nanmin(a):8.3f} max {np.nanmax(a):8.3f} nan {np.isnan(a).mean():.3f} "
                  f"dtype {ds[v].encoding.get('dtype')} scale {ds[v].encoding.get('scale_factor')}")
        p = ds.water_temp.isel(time=0).sel(lat=34.0, lon=139.5, method="nearest")
        print("  T at 34N 139.5E, every 4th level:", np.round(p.values[::4], 2))
