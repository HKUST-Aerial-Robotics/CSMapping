# Run CSMapping

CSMapping builds a semantic vector map from one drive and trains and evaluates a multi-drive prior on nuScenes. Single-session mapping supports nuScenes and Argoverse 2 (AV2) with MapTRv2 or MapTracker exports.

## Install

Clone this repository and create a Linux environment with Python 3.11 or 3.12. Install a C++17 compiler, Eigen 3.3 or later, and the Python development headers for your interpreter. On Ubuntu, use `build-essential`, `libeigen3-dev` and the matching `python3-dev` package. Set `CMAKE_ARGS=-DEigen3_DIR=/path/to/eigen3/cmake` if CMake cannot find Eigen in its standard prefixes.

```bash
git clone https://github.com/HKUST-Aerial-Robotics/CSMapping.git CSMapping
cd CSMapping
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install ./third_party/cdtw
python -m csmapping --help
python - <<'PY'
import numpy as np
from cdtw_python import length_matching
curve = np.array([[0., 0.], [1., 0.], [2., 0.]])
cost, intervals = length_matching(curve, curve, 0.5)
assert cost == 0 and np.allclose(intervals, [[0., 0.], [1., 1.], [2., 2.]])
PY
```

Run every command from the repository root; the code runs from the source tree without installing CSMapping itself. Only the CDTW binding is compiled and installed. Install the PyTorch build for your CUDA runtime before `requirements.txt` when you need a specific GPU build. CUDA accelerates vector fitting and is used for the paper checkpoints, training and evaluation. Use `--gpus 0` for a CPU training diagnostic or `--device cpu` for a CPU evaluation diagnostic. [PyTorch builds](https://pytorch.org/get-started/locally/) · [CDTW provenance and GPLv3](../THIRD_PARTY_NOTICES.md)

## Download weights and prepared data

The released weights and the prepared data of the paper protocol are on Hugging Face. They are derived from nuScenes, AV2 and OpenStreetMap and are for non-commercial use under CC BY-NC-SA 4.0. The OpenStreetMap-derived parts also follow the ODbL.

```bash
export INPUTS=/path/to/inputs
export RUNS=/path/to/runs
python -m pip install -U huggingface_hub
hf download GeorgeJay98/CSMapping --local-dir "$INPUTS"
hf download GeorgeJay98/CSMapping-data --repo-type dataset --include 'processed/v1/*' --local-dir data
export DERIVED="$PWD/data/processed/v1"
python -m csmapping prepare verify --data-root "$DERIVED"
grep ' frozen/' configs/frozen-inputs.sha256 | (cd "$INPUTS" && sha256sum -c)
```

| Repository | Content | Size |
| --- | --- | ---: |
| [`GeorgeJay98/CSMapping`](https://huggingface.co/GeorgeJay98/CSMapping) | `frozen/vae-050000.ckpt`, `frozen/dit-sd-200000.ckpt`, `frozen/dit-none-200000.ckpt`, `frozen/gaussian_basis_4096.pth`, `frozen/splits/{train,val}.parquet` | 1.5 GB |
| [`GeorgeJay98/CSMapping-data`](https://huggingface.co/datasets/GeorgeJay98/CSMapping-data) `processed/v1/` | Scenes for the four dataset and detector pairs, 224 regions with last cumulative observations, training patches, splits, vector initializers and SD condition rasters | 18 GB |
| `CSMapping-data` `demo/` | Demo videos and the prepared Region 008 demo assets | 0.1 GB |

Skip the patches with `--exclude 'processed/v1/patches/*'` if you only map single drives or evaluate. Training needs the patches. The frozen splits equal `splits/nuscenes/exclude-10/` in the prepared data. With these files you can skip the next section and run single-session mapping, crowdsourced evaluation and training directly.

## Prepare data

Prepare into a new derived version when you start from the raw datasets.

```bash
export DERIVED=/path/to/processed/v2
```

Choose one recipe per output data version. A crowdsourced recipe includes the nuScenes MapTRv2 scene stage. Keep source datasets, detector environments, derived outputs and checkpoints in separate directories.

| Workflow | Recipe | Inputs |
| --- | --- | --- |
| nuScenes single session | [prepare-nuscenes-single.toml](../configs/prepare-nuscenes-single.toml) | `v1.0-trainval/scene.json`, `v1.0-test/scene.json`, `nuscmap_results.json` and matching `nuscenes_map_infos_temporal_all.pkl` |
| AV2 single session | [prepare-av2-single.toml](../configs/prepare-av2-single.toml) | AV2 Sensor validation log folders with `city_SE3_egovehicle.feather` and `map/log_map_archive_*.json`, `av2map_results.json` and matching `av2_gt_map_anns_val.json` |
| nuScenes crowdsourced | [prepare-nuscenes-crowdsourced.toml](../configs/prepare-nuscenes-crowdsourced.toml) | nuScenes MapTRv2 inputs, nuScenes Map Expansion HD maps and city-specific SD shapefiles |

Obtain nuScenes and AV2 through their official distribution channels. For crowdsourced reproduction, use Map Expansion v1.3 and matching SD maps for Boston Seaport, Singapore One North, Holland Village and Queenstown. Each SD shapefile uses its city name, WGS84 longitude/latitude line geometry and a `type` field with OSM road categories. Keep the SHP, SHX, DBF and PRJ together. Use the reference extract for the reported scores. A fresh OSM export can change coverage and scores. [nuScenes downloads](https://www.nuscenes.org/download) · [AV2 Sensor format](https://argoverse.github.io/user-guide/datasets/sensor.html) · [OpenStreetMap attribution and license](https://www.openstreetmap.org/copyright)

```bash
recipe=prepare-nuscenes-crowdsourced.toml
cp "configs/$recipe" "$INPUTS/$recipe"
# Edit both args and inputs if your dataset or detector file paths differ.
scripts/prepare_data.sh "$DERIVED" "$INPUTS/$recipe" --check
scripts/prepare_data.sh "$DERIVED" "$INPUTS/$recipe"
python -m csmapping prepare verify --data-root "$DERIVED"
```

The check scans declared inputs and stage dependencies before preparation. Input paths and relative CLI arguments resolve beside the TOML. Output and derived dependencies use `DERIVED`. On interruption, rerun the same plan. The pipeline checks stage receipts, and each writer reuses published shards by ID and source signature. The `verify` command reads back the SHA-256 of every published file. Use a new derived version if the inputs or processing settings change. The [combined example](../configs/data-plan.example.toml) also shows how to keep multiple detector collections together.

| Stage | Output under `DERIVED` |
| --- | --- |
| `maptr-scenes` / `tracker-scenes` | `scenes/<dataset>/<detector>/` with per-scene timestamps, poses, vectors and optional GT in Parquet |
| `regions` | `regions/` with location, HD GT and source sessions, plus `observations/` with the last cumulative raster for each region |
| `patches` | `patches/nuscenes/` with HD/SD geometry and SD filtering in Arrow IPC |
| `splits` | `splits/nuscenes/exclude-10/` with train and validation membership |
| `initializers` | `vector_initializers/recomputed/` with the re-fitted regional vector maps |
| `sd-conditions` | `conditions/sd/` with cached evaluation rasters |

The MapTRv2 converters consume paired exports. The nuScenes JSON contains `results`, sample tokens, timestamps, LiDAR-to-global rotation and translation, location, and detections. The trusted annotation pickle joins sample tokens to scenes and local GT. AV2 joins predictions and GT by `<log-id>_<timestamp-ns>`, then joins official pose rows by timestamp. Use only trusted files for pickle imports. For a map-only run, omit `--annotations` and the matching `inputs` entry. nuScenes predictions must then include `scene_token`.

With an existing MapTracker bundle, use the MapTracker stage from the combined plan or call the converter directly.

```bash
python -m csmapping prepare tracker-scenes --dataset nuscenes --data-root "$DERIVED" \
  --bundle "$INPUTS/detectors/maptracker_nuscenes_scenes.pkl"
```

Use `--scene-dir /path/to/scene-pickles` for individual scene files. Each scene needs `trajectory` and `frames` of the same length and may include `gt_frames`. For raw detector reruns, see the independent, pinned [detector workflows](detectors.md).

## Build a map for one drive

```bash
python -m csmapping single-session --data-root "$DERIVED" --dataset nuscenes --detector maptrv2 \
  --limit 1 --output-dir "$RUNS/single-smoke"
```

`maps.json` is the portable vector output. Each scene contains typed geometries with semantic names and coordinates in the source dataset's metric world frame. The runner also writes `maps.pkl`, `metrics.json`, `scene_results.csv` and `mean_stats.csv`. For scenes with GT, it scores each original keyframe and averages the frame results, then averages the three class IoUs. When GT is absent, summary fields for unscored quantities are empty. For all validation scenes omit `--limit`. For a named drive use `--scene-id`. Add `--split all` to include prepared scenes outside the validation split. Use `--dataset av2` or `--detector maptracker` with the corresponding scene collection.

## Train the crowdsourced prior

Train one VAE or supply a compatible trained VAE. Both DiT conditions consume the same train and validation split and frozen VAE. Training excludes patches at most 10 m from a test-region center. To reproduce the original validation membership exactly, use the frozen split files.

```bash
python -m csmapping train --stage vae --condition none --data-root "$DERIVED" \
  --output-dir "$RUNS/vae" --gpus 8 --global-batch-size 256 --max-steps 50000
# Supply --bootstrap-vae /path/to/compatible/diffusers-vae when using that initialization.

export VAE="$RUNS/vae/checkpoints/last.ckpt"
for condition in sd none; do
  python -m csmapping train --stage dit --condition "$condition" --data-root "$DERIVED" \
    --vae-checkpoint "$VAE" --output-dir "$RUNS/dit-$condition" \
    --gpus 8 --global-batch-size 192 --max-steps 200000
done
```

The paper setup uses eight GPUs, VAE local batch 32, DiT local batch 24 and accumulation 1. The CLI requires global batch size to divide evenly across devices. Use `--resume PATH` with the matching stage, SD condition, VAE and data to restore weights, optimizer, and step. `training.json` records data and initialization paths, split hashes, batch and step settings. The official training results use 190,091 training patches and 1,000 historical validation patches.

## Evaluate crowdsourced mapping

Use the fixed 4,096-dimensional basis and one DiT checkpoint per condition for the paper protocol. Choose `recomputed` for newly fitted vectors and `historical` for the frozen initializer. The SD run uses the prepared cache. If a cache is unavailable, pass `--raw-nuscenes-root` with the HD maps.

```bash
export BASIS=/path/to/gaussian_basis_4096.pth
for condition in sd none; do
  python -m csmapping evaluate --condition "$condition" --data-root "$DERIVED" \
    --initializer-source recomputed --vae-checkpoint "$VAE" \
    --dit-checkpoint "$RUNS/dit-$condition/checkpoints/last.ckpt" \
    --basis "$BASIS" --batch-size 1 --num-iterations 60 --threshold 0.5 \
    --output-dir "$RUNS/eval-$condition"
done
```

Evaluation writes region maps and curves to `regions/<region-id>.npz`, and Visible and Full IoU, precision, recall and F1 to JSON and CSV. The summary weights each region equally. Add `--region-id 008` to select a single real region. For parallel evaluation, start one or more processes per GPU with the same settings and unique `--shard-id` in `[0, --total-shards)`. Give each process a distinct output path and pass every completed shard to the aggregator.

```bash
python -m csmapping evaluate-aggregate --output-dir "$RUNS/eval-sd-summary" "$RUNS/eval-sd"/shard-*
# For a subset, pass the same --region-id arguments used during evaluation.
```

The aggregation command checks shared checkpoint and scoring settings, unique region IDs, map file coverage and complete per-class metric rows. It validates against the canonical data referenced by the shards, or `--data-root` when that dataset was relocated.

Recomputed initializers can differ from archived initializers across numerical environments. In Region 187, the sources before and after the mapping refactor produced identical vectors and rasters under the same CUDA runtime. Against the older archived initializers, both runs changed 10 of 80 vectors and 32 boundary pixels. Select `historical` for a frozen paper-protocol comparison.

### Frozen paper-protocol regression

Use the downloaded 224-region data, its historical initializer, the frozen 50,000-step VAE and the two 200,000-step DiTs. The [SHA-256 manifest](../configs/frozen-inputs.sha256) lists the frozen weights and splits under `INPUTS/frozen/`, and the raw dataset files of the reported runs under the other `INPUTS` folders.

```bash
export FROZEN_WEIGHTS="$INPUTS/frozen"
for condition in sd none; do
  python -m csmapping evaluate --condition "$condition" --data-root "$DERIVED" \
    --initializer-source historical --vae-checkpoint "$FROZEN_WEIGHTS/vae-050000.ckpt" \
    --dit-checkpoint "$FROZEN_WEIGHTS/dit-$condition-200000.ckpt" \
    --basis "$FROZEN_WEIGHTS/gaussian_basis_4096.pth" \
    --num-iterations 60 --batch-size 1 --threshold 0.5 \
    --output-dir "$RUNS/paper-$condition"
done
```

Target Visible / Full mIoU for the independently trained frozen DiTs is 58.9728 / 55.6368 (SD) and 57.6006 / 54.0976 (no SD). Use one region per optimization batch for comparison. Larger batches can change the optimized predictions.

## Troubleshoot

- **Missing or unreadable input.** Use the recipe's `--check` and confirm the path is relative to the TOML or absolute. Verify the matching dataset split and detector export. The prepare recipes never require detector runtimes for existing exports.
- **Changed source/version.** Preserve the current derived root. Prepare into a new root after changing sources, selection or processing settings. Run `prepare verify` when checking transfers or possible file corruption.
- **Missing initializer or SD condition.** Check `--initializer-source` and the region coverage. Run the respective initialization and SD stages if your data plan has no cache.
- **CDTW import or Eigen failure.** Confirm that `third_party/cdtw` was installed with the same Python, then check C++17 and Eigen discovery. The smoke match above verifies the native extension before mapping.
- **Training or evaluation fails to load weights.** Check that the VAE and DiT use the same architecture and the DiT checkpoint matches the condition. A training resume also requires optimizer state. Start with the small fixture run to isolate dependency failures.

See [the synthetic quick start](smoke-test.md) for all three preparation recipes, end-to-end checkpoints and both evaluations on a single GPU without downloading datasets or pretrained models.

<a id="simple-single-session-mode"></a>
## Simple single-session mode

`--geometry simple` keeps the paper's association, grid fusion, Chebyshev/GNC fitting and scoring, and changes four things:

| Step | What it does |
| --- | --- |
| Line linking | Divider and road-edge clusters whose cells come within 3 grid cells are joined only if the gap continues both pieces end to end along their local direction. Parallel lines and crosswalks keep the paper's 8-neighbour clusters. The truncator keeps an observation across at most 3 samples outside its cluster. |
| Thin-ring filter | In the road-edge fallback, concave or convex hull rings with 2 · area / perimeter below 0.5 m are dropped. Such a ring traces an open line out and back. |
| Generic refinement, CDTW recovery | Uniform geometric and evidence checks for all curve families, then a CDTW-matched normal correction towards offsets on which at least three frames agree. Edits that add reversals, zigzags or crossings are rejected. |
| Fold merge, length filter | A divider or road edge running out and back along itself (arms within 1.6 m) becomes one line at the distance-weighted median of the raw detections between the arms. Curves shorter than 2 m are dropped. |

```bash
python -m csmapping single-session --data-root "$DERIVED" --dataset nuscenes --detector maptracker \
  --geometry simple --output-dir "$RUN/simple"
```

`--geometry paper` (default) reproduces the published table. Grid sizes, voting, thresholds, detector score threshold and the evaluator are identical in both modes. On the 600 validation records (23,800 keyframes) of the four dataset and detector pairs, the frame-weighted mIoU is 36.788% for `paper` and 37.763% for `simple` (per pair: nuScenes MapTRv2 33.137%, nuScenes MapTracker 41.269%, AV2 MapTRv2 33.100%, AV2 MapTracker 43.572%). The `paper` maps equal the frozen reference coordinate by coordinate.
