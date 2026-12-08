"""Validate and combine independent evaluation shards with the paper's region weighting."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from ..mapping.labels import CLASSES
from ..storage import CanonicalDataset


PROTOCOL = ("condition", "data_root", "initializer_source", "vae_checkpoint", "dit_checkpoint",
            "basis", "num_iterations", "batch_size", "threshold", "curve_threshold")
AREAS = ("visible", "full")
METRICS = ("iou", "precision", "recall", "f1")


def _read_shard(shard, map_names):
    summary = json.loads((shard / "metrics.json").read_text())
    ids = summary["regions"]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"No regions or duplicate region IDs in {shard}")
    files = {file.stem for file in (shard / "regions").glob("*.npz")}
    if set(ids) != files:
        raise ValueError(f"Region map files do not match the manifest in {shard}")

    scores = {key: {area: {name: {} for name in map_names} for area in AREAS} for key in ids}
    with (shard / "area-metrics.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = ["region", "area", "map", "metric", *CLASSES]
        if reader.fieldnames != fields:
            raise ValueError(f"Unexpected metrics CSV columns in {shard}")
        for row in reader:
            key, area, name, metric = (row[field] for field in fields[:4])
            if key not in scores or area not in AREAS or name not in map_names or metric not in METRICS:
                raise ValueError(f"Unexpected metric key {(key, area, name, metric)!r} in {shard}")
            values = [float(row[cls]) for cls in CLASSES]
            if metric in scores[key][area][name] or any(not isfinite(value) for value in values):
                raise ValueError(f"Duplicate or non-finite metric in {shard}: {row}")
            scores[key][area][name][metric] = values
    for key, areas in scores.items():
        if any(set(group) != set(METRICS) for maps in areas.values() for group in maps.values()):
            raise ValueError(f"Incomplete region metrics for {key} in {shard}")
    return summary, scores


def aggregate(shards, output, *, data_root=None, region_ids=None):
    from .evaluate import PAPER_MAPS, _mean_scores

    shards = [Path(shard).resolve() for shard in shards]
    output = Path(output).resolve()
    if output in shards:
        raise ValueError("The aggregate output must be separate from all input shards")
    summaries = []
    regions = {}
    for shard in shards:
        summary, scores = _read_shard(shard, PAPER_MAPS)
        if summaries and any(summary[key] != summaries[0][key] for key in PROTOCOL):
            raise ValueError(f"Evaluation protocol differs in {shard}")
        duplicates = set(regions).intersection(scores)
        if duplicates:
            raise ValueError(f"Regions occur in multiple shards: {sorted(duplicates)}")
        summaries.append(summary)
        regions.update(scores)

    if not summaries:
        raise ValueError("Supply at least one evaluation shard")
    metadata = {key: summaries[0][key] for key in PROTOCOL}
    available = set(CanonicalDataset(data_root or metadata["data_root"]).region_ids())
    expected = available if region_ids is None else set(region_ids)
    if not expected or not expected <= available:
        raise ValueError(f"No regions selected or requested IDs absent from the canonical dataset: {sorted(expected - available)}")
    if set(regions) != expected:
        raise ValueError(f"Region coverage differs. Missing: {sorted(expected - regions.keys())}. "
                         f"Unexpected: {sorted(regions.keys() - expected)}.")
    regions = dict(sorted(regions.items()))
    summary = {**metadata, "regions": list(regions), "shards": [str(shard) for shard in shards],
               "cached_sd_regions": sum(row.get("cached_sd_regions", 0) for row in summaries),
               "results_percent": _mean_scores(regions)}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".aggregate-") as folder:
        stage = Path(folder)
        (stage / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
        with (stage / "area-metrics.csv").open("w", newline="") as handle:
            rows = csv.writer(handle)
            rows.writerow(["region", "area", "map", "metric", *CLASSES])
            for region, areas in regions.items():
                for area, maps in areas.items():
                    for name, metrics in maps.items():
                        for metric, values in metrics.items():
                            rows.writerow([region, area, name, metric, *values])
        for filename in ("metrics.json", "area-metrics.csv"):
            (stage / filename).replace(output / filename)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m csmapping evaluate-aggregate", description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, help="Read region IDs from this copy of the evaluated dataset")
    parser.add_argument("--region-id", action="append", help="Expected region when evaluating a subset")
    parser.add_argument("shards", type=Path, nargs="+")
    args = parser.parse_args(argv)
    summary = aggregate(args.shards, args.output_dir, data_root=args.data_root, region_ids=args.region_id)
    print(json.dumps({area: summary["results_percent"][area]["optimized_map"] for area in AREAS}, indent=2))
