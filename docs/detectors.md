# Regenerate optional detector exports

Use the [data preparation recipes](reproduction.md) directly when you already have predictions and annotations. The detector route runs separately from the CSMapping environment. It requires dataset access, compatible pretrained detector checkpoints, and a CUDA GPU. Use only trusted checkpoint and annotation files.

| Detector | Official source revision | CSMapping release patch |
| --- | --- | --- |
| MapTRv2 | [hustvl/MapTR e03f097](https://github.com/hustvl/MapTR/commit/e03f097abef19e1ba3fed5f471a8d80fbfa0a064) | [maptr.patch](../scripts/detectors/patches/maptr.patch) retains the nuScenes and AV2 experiment model configurations, converters, matching annotation paths and native prediction formatter. |
| MapTracker | [woodfrog/maptracker 684494b](https://github.com/woodfrog/maptracker/commit/684494b92c31cc9246d4e3dd2aa7edfbcc0e4432) | [maptracker.patch](../scripts/detectors/patches/maptracker.patch) retains the old-split experiment configurations, GT tracks and the native scene converter. [Research-use terms](https://github.com/woodfrog/maptracker/blob/684494b92c31cc9246d4e3dd2aa7edfbcc0e4432/LICENSE) |

The reviewed patches derive from experiment revisions `e4e94064eba2059817e069183ea63164a5e752d2` and `b99027ee751ac863107fe8de9c01041cc113924a`. The patches include the CUDA/PyTorch compatibility changes used for inference. The checkout command fetches the official commit, verifies its SHA and checks the patch before applying it. The exporter supplies data and output paths explicitly. Training, publication, and visualization scripts from the experiment checkouts are outside this route.

## Build the detector environment

The tested combination was Linux x86-64, Python 3.12.11, PyTorch 2.8.0 with CUDA 12.8, and MMCV 1.7.2. Set `CUDA_HOME` to a CUDA 12.8 development toolkit with nvcc and use a compiler supported by that toolkit. Set `TORCH_CUDA_ARCH_LIST` for your GPU if no GPU is visible during compilation. Keep separate detector environments because their OpenMMLab package versions differ.

From the CSMapping clone, choose one detector and a fresh checkout path. These commands install into an active Python 3.12 virtual environment.

```bash
export CSMAPPING="$PWD"
export DETECTOR=maptrv2   # or maptracker
export DETECTOR_SRC=/path/to/new-detector-checkout
bash "$CSMAPPING/scripts/detectors/checkout.sh" "$DETECTOR" "$DETECTOR_SRC"

python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'setuptools==69.5.1' wheel ninja 'numpy==1.26.4' \
  'scipy==1.16.2' 'matplotlib==3.10.7' 'numba==0.61.2' 'yapf==0.40.1' \
  'Shapely==1.8.5.post1' 'av2==0.3.6' 'nuscenes-devkit==1.1.11' \
  'opencv-python<4.12' 'scikit-image==0.25.2' 'tifffile==2024.12.12' \
  'lyft-dataset-sdk==0.0.8' 'plyfile==1.0.3' 'trimesh==3.23.5' \
  'scikit-learn==1.5.2' 'Cython==0.29.37' 'mmengine==0.10.7' \
  addict einops ftfy imageio ijson motmetrics pycocotools tensorboard termcolor timm tqdm

export MMCV_SRC=/path/to/new-mmcv-checkout
git clone https://github.com/open-mmlab/mmcv.git "$MMCV_SRC"
git -C "$MMCV_SRC" checkout --detach 4c01b026f0afa5a91a5f54aea313788da1e40f95
git -C "$MMCV_SRC" apply "$CSMAPPING/scripts/detectors/patches/mmcv-cu128.patch"
(cd "$MMCV_SRC" && MMCV_WITH_OPS=1 FORCE_CUDA=1 python setup.py build_ext --inplace)
export PYTHONPATH="$MMCV_SRC:$DETECTOR_SRC:$DETECTOR_SRC/mmdetection3d"
```

For MapTRv2, install the two original OpenMMLab Python packages and align their import version guards with the tested MMCV revision. Run this in the isolated MapTRv2 environment. Its MMDetection3D fork and geometric attention are part of the pinned MapTR checkout.

```bash
python -m pip install mmdet==2.19.0 mmsegmentation==0.19.0
python - <<'PY'
from importlib.util import find_spec
from pathlib import Path
import re

for package, guard in (("mmdet", "mmcv_maximum_version"), ("mmseg", "MMCV_MAX")):
    path = Path(find_spec(package).origin)
    source = path.read_text()
    updated, matches = re.subn(rf"(?m)^{guard}\s*=\s*'[^']*'", f"{guard} = '1.7.2'", source)
    if matches != 1:
        raise ValueError(f"Unexpected MMCV guard in {path}")
    path.write_text(updated)
PY
(cd "$DETECTOR_SRC/mmdetection3d" && FORCE_CUDA=1 python setup.py build_ext --inplace)
GKT="$DETECTOR_SRC/projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn"
(cd "$GKT" && FORCE_CUDA=1 python setup.py build_ext --inplace)
export PYTHONPATH="$PYTHONPATH:$GKT"
```

For MapTracker, use the research checkout and the pinned MMDetection3D dependency.

```bash
python -m pip install mmdet==2.28.2 mmsegmentation==0.30.0 mmcls==0.25.0
git clone https://github.com/open-mmlab/mmdetection3d.git "$DETECTOR_SRC/mmdetection3d"
git -C "$DETECTOR_SRC/mmdetection3d" checkout --detach 47285b3f1e9dba358e98fcd12e523cfd0769c876
git -C "$DETECTOR_SRC/mmdetection3d" apply "$CSMAPPING/scripts/detectors/patches/mmdet3d-cu128.patch"
(cd "$DETECTOR_SRC/mmdetection3d" && FORCE_CUDA=1 python setup.py build_ext --inplace)
```

## MapTRv2 exports

For nuScenes, use official full trainval and test data, HD map expansion and CAN bus data. Generate the native temporal infos in the detector environment, or supply the matching trusted annotation already used by the detections. Use `v1.0` for both official splits. For AV2, generate validation infos from the official sensor root. Use the sensor root's `val` child when exporting or when preparing CSMapping.

```bash
export RAW_NUSC=/path/to/nuScenes
export CANBUS_ROOT=/path/containing/can_bus
export AV2_SENSOR=/path/to/argoverse2/sensor
export DETECTOR_RUN=/path/to/detector-run
mkdir -p "$DETECTOR_RUN"
(
  cd "$DETECTOR_SRC"
  python tools/maptrv2/custom_nusc_map_converter.py --root-path "$RAW_NUSC" \
    --canbus "$CANBUS_ROOT" --version v1.0 --workers 8 \
    --out-dir "$DETECTOR_RUN/nuscenes-infos"
  python tools/maptrv2/custom_av2_map_converter.py --data-root "$AV2_SENSOR" \
    --split val --nproc 8 --out-dir "$DETECTOR_RUN/av2-infos"
)
```

Pass a checkpoint matching the selected config. The exporter uses the native prediction format and copies an existing matching `--map-gt` file when provided. Otherwise it writes the GT export using the native formatter. The nuScenes data recipe uses the per-sample annotation in the original temporal infos. The AV2 exporter reads official log map files when it needs a map index and writes `av2_gt_map_anns_val.json`. Add `--limit-frames 5` for a quick inference check. Without a limit, inference returns the whole detector split.

```bash
python "$CSMAPPING/scripts/detectors/export.py" \
  --checkout "$DETECTOR_SRC" --dataset nuscenes --raw-root "$RAW_NUSC" \
  --annotations "$DETECTOR_RUN/nuscenes-infos/nuscenes_map_infos_temporal_all.pkl" \
  --output-dir "$DETECTOR_RUN/nuscenes-export" \
  infer --detector maptrv2 --checkpoint "$NUSC_MAPTR_CHECKPOINT"

python "$CSMAPPING/scripts/detectors/export.py" \
  --checkout "$DETECTOR_SRC" --dataset av2 --raw-root "$AV2_SENSOR/val" \
  --annotations "$DETECTOR_RUN/av2-infos/av2_map_infos_val.pkl" \
  --output-dir "$DETECTOR_RUN/av2-export" \
  infer --detector maptrv2 --checkpoint "$AV2_MAPTR_CHECKPOINT"
```

Use `nuscenes-export/nuscmap_results.json` plus `nuscenes_map_infos_temporal_all.pkl` for nuScenes. Use `av2-export/av2map_results.json` plus `av2-export/av2_gt_map_anns_val.json` for AV2. The CSMapping prepare step resolves poses by stable sample or log ID.

## MapTracker research exports

Follow the pinned upstream data converters to obtain `nuscenes_map_infos_val.pkl` or `av2_map_infos_val.pkl` and, for AV2 old split, place the upstream `maptrv2_val_samples_info.pkl` next to its validation annotations. Existing trusted GT tracks can be supplied. Otherwise the scene converter generates matching tracks in the same environment, for the scenes present in the export. Use the old-split stage-three checkpoint matching the dataset. Add `--first-scene` for an end-to-end smoke test on one whole drive.

```bash
# Set these inputs for nuscenes, or set DATASET=av2 and use the AV2 val split.
export DATASET=nuscenes
export RAW="$RAW_NUSC"
export INFOS=/path/to/nuscenes_map_infos_val.pkl

python "$CSMAPPING/scripts/detectors/export.py" \
  --checkout "$DETECTOR_SRC" --dataset "$DATASET" --raw-root "$RAW" \
  --annotations "$INFOS" --output-dir "$DETECTOR_RUN/tracker-inference" \
  infer --detector maptracker --checkpoint "$TRACKER_CHECKPOINT"

python "$CSMAPPING/scripts/detectors/export.py" \
  --checkout "$DETECTOR_SRC" --dataset "$DATASET" --raw-root "$RAW" \
  --annotations "$INFOS" --output-dir "$DETECTOR_RUN/tracker-converted" \
  tracker-scenes --predictions "$DETECTOR_RUN/tracker-inference/pos_predictions.pkl"

python -m csmapping prepare tracker-scenes --dataset "$DATASET" --data-root "$DERIVED" \
  --scene-dir "$DETECTOR_RUN/tracker-converted/scenes"
```

Use the CSMapping Python environment for the final command. The converter checks that prediction and annotation tokens match in order. It uses tolerances of 0.02 m for the nuScenes merged lines and 0.2 m for AV2. Use `--simplify` only to match a known reference. Use `--gt-tracks PATH` to reproduce trusted stored GT tracks exactly.

If an existing infos pickle points to an old data mount, pass `--rebase OLD=NEW` before the subcommand. The exporter rewrites path prefixes into a private copy. A dataset sample-count or token mismatch usually indicates a different validation split, AV2 index or annotation version. Use a fresh output directory when changing inputs. The pretrained checkpoint and camera files must be readable by the detector process.

The patch is optional research tooling. Dataset and checkpoint access is governed by their original terms. [MapTR checkpoint source](https://github.com/hustvl/MapTR/tree/e03f097abef19e1ba3fed5f471a8d80fbfa0a064) · [MapTracker data and checkpoint instructions](https://github.com/woodfrog/maptracker/blob/684494b92c31cc9246d4e3dd2aa7edfbcc0e4432/docs/data_preparation.md) · [Third-party notices](../THIRD_PARTY_NOTICES.md)
