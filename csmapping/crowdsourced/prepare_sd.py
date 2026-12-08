"""Materialize the SD conditions for canonical crowdsourced regions."""

import argparse
from pathlib import Path

from csmapping.storage import CanonicalDataset, CanonicalWriter

from .sd_raster import SDRasterizer


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m csmapping prepare sd-conditions")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--source-data", type=Path, help="Canonical region source, defaults to --data-root")
    parser.add_argument("--raw-root", "--raw-nuscenes-root", type=Path, required=True)
    args = parser.parse_args(argv)
    dataset = CanonicalDataset(args.source_data or args.data_root)
    ids = dataset.region_ids()
    if not ids:
        raise ValueError("No canonical region records found")
    rasterize = SDRasterizer(args.raw_root)
    records = ((key, rasterize(dataset.read_region(key))) for key in ids)
    output = CanonicalWriter(args.data_root).write_sd_conditions(records)
    print(f"Prepared {len(ids)} SD conditions in {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
