"""Inventory of a downloaded region: days present, partial, missing on the server, absent, size.

    xhycom-inventory --region-dir $DATA_DIR/HYCOM/lat33.0-36.5_lon137.5-141.8 [--verify]

Reads the MANIFEST.tsv / MISSING.tsv written by xhycom.download; ``--verify`` re-computes the
sha256 of every file against the manifest. ``known_issues.json`` (carried from hycom_dl) lists
the gaps HYCOM documents (FAQ 471, 477) for comparison with what the server actually returned.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .download import read_tsv, sha256


def known_issues() -> dict:
    return json.loads((Path(__file__).parent / "known_issues.json").read_text())


def summarize(region_dir: Path, verify: bool = False) -> pd.DataFrame:
    rows = []
    for ydir in sorted(Path(region_dir).glob("*/[0-9][0-9][0-9][0-9]")):
        man = read_tsv(ydir / "MANIFEST.tsv")
        mis = read_tsv(ydir / "MISSING.tsv")
        files = sorted(ydir.glob("hycom_*.nc"))
        if len(man):
            man = man.drop_duplicates("file", keep="last")
        bad_hash = []
        if verify and len(man):
            for _, r in man.iterrows():
                f = ydir / r["file"]
                if not f.exists() or sha256(f) != r["sha256"]:
                    bad_hash.append(r["file"])
        listed = set(man["file"]) if len(man) else set()
        rows.append({
            "source": ydir.parent.name, "year": ydir.name,
            "files": len(files), "in_manifest": len(listed),
            "not_in_manifest": len([f for f in files if f.name not in listed]),
            "partial": int((man["status"] == "partial").sum()) if len(man) else 0,
            "missing_days": ",".join(mis.loc[mis["what"] == "day", "date"].drop_duplicates()) if len(mis) else "",
            "partial_days": ",".join(mis.loc[mis["what"] == "records", "date"].drop_duplicates()) if len(mis) else "",
            "GB": sum(f.stat().st_size for f in files) / 1e9,
            "first": files[0].stem[-8:] if files else "", "last": files[-1].stem[-8:] if files else "",
            "bad_hash": ",".join(bad_hash),
        })
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--region-dir", required=True)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args(argv)
    df = summarize(Path(a.region_dir), a.verify)
    with pd.option_context("display.width", 250, "display.max_colwidth", 80, "display.max_rows", 500):
        print(df.to_string(index=False))
    if len(df):
        print(f"total {df['files'].sum()} files, {df['GB'].sum():.2f} GB")
    return 1 if len(df) and (df["bad_hash"] != "").any() else 0


if __name__ == "__main__":
    sys.exit(main())
