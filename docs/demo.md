# Render the mapping demos

Both demos use raw images, LiDAR, calibration, poses and HD maps from nuScenes v1.0-trainval. The single-drive demo shows `scene-0093` in Boston Seaport with MapTracker detections. The multi-drive demo shows Region 008. The finished videos are in the `demo/` folder of the [data repository](https://huggingface.co/datasets/GeorgeJay98/CSMapping-data/tree/main/demo).

## Setup

Follow the [install guide](reproduction.md#install) and run the commands from the repository root. Download the prepared data and weights as described in the [run guide](reproduction.md#download-weights-and-prepared-data). The renderers need FFmpeg and ffprobe with `libx264`.

```bash
hf download GeorgeJay98/CSMapping-data --repo-type dataset --include 'demo/*' --local-dir data

RAW=/path/to/nuscenes                # v1.0-trainval metadata, samples, sweeps and maps/expansion
DATA="$PWD/data/processed/v1"
DEMO="$PWD/data/demo"
WEIGHTS="$INPUTS/frozen"
RUN=/path/to/demo-run
```

The exporters read `maps.pkl` with pickle. Only pass files that your own runs produced.

## Single drive

The video follows the car over a LiDAR mesh of the drive. Thin lines show the raw detections of past frames and bold lines show the current frame. The inset in the top right corner is a cylindrical panorama of the front-left, front and front-right cameras. At the end, the camera lifts to a top view aligned with the map's long axis. Three wipes then show the stitched raw detections, the CSMapping vector map and the full ground truth. The example uses MapTracker on `scene-0093`. You can change the detector and the scene.

```bash
SCENE=scene-0093

# 1. Map this drive in simple mode
python -m csmapping single-session --data-root "$DATA" --dataset nuscenes --detector maptracker \
  --geometry simple --scene-id "$SCENE" --output-dir "$RUN/map"

# 2. Export per-frame detections, the final map and the full ground truth in the nuScenes world frame,
#    and check poses, cameras and LiDAR
python -m csmapping.demo.single_export --raw-root "$RAW" --data-root "$DATA" --scene-id "$SCENE" \
  --detector maptracker --maps "$RUN/map/maps.pkl" --output-dir "$RUN/export"

# 3. LiDAR mesh: static returns (vehicles and pedestrians removed with the annotated boxes),
#    ground and facade mesh, intensity texture, facade colors from the side cameras
M="$RUN/mesh"
python -m csmapping.demo.white.static_lidar --raw "$RAW" --sensors "$RUN/export/sensors.json" \
  --scene-map "$RUN/export/scene-map.json" --scene "$SCENE" --output "$M"
python -m csmapping.demo.white.bake_mesh --kind single --raw "$RAW" --sensors "$RUN/export/sensors.json" \
  --returns "$M/static-returns.npz" --previous "$M/$SCENE-static-mesh.npz" --sources "$SCENE" \
  --output "$M/$SCENE-white-mesh.npz"
python -m csmapping.demo.white.surround_sensors --raw "$RAW" --sensors "$RUN/export/sensors.json" \
  --output "$M/surround-sensors.json"
python -m csmapping.demo.white.refine_facades --raw "$RAW" --sensors "$M/surround-sensors.json" \
  --scene "$SCENE" --asset "$M/$SCENE-white-mesh.npz" --output "$M/$SCENE-white-textured.npz"

# 4. Render
python -m csmapping.demo.white.single --scene-export "$RUN/export" --raw-root "$RAW" \
  --mesh "$M/$SCENE-white-textured.npz" --output "$RUN/single-session.mp4"
```

Add `--width 640 --height 360` or `--still 5 12 20 26 31` for a quick preview. `--style original|dark|clean` changes the mesh shading. `--progress accumulate` shows the accumulated semantic grid instead of the stitched detections. `--front-only` uses only the front camera. MapTracker records use a scene-local frame. The exporter fits a rigid transform from all keyframe positions to the nuScenes world poses and stops if the residual exceeds 5 cm. `*.frames.csv` maps every video frame to its camera token, keyframe count and stage. `*.verify.json` records the encoding and full-decode check.

## Multiple drives

The video opens with two drives, `scene-0582` and `scene-0769`, that pass the same crosswalk on Fargo Street. The other 16 drives then join one by one, each with its front-camera field of view and image, adding 536 real observations in total. The film ends with every step of the 60-step optimization with the SD-conditioned model.

```bash
# 1. Export the observations of each drive in Region 008
python -m csmapping.demo.crowd export --data-root "$DATA" --raw-nuscenes-root "$RAW" --region-id 008 \
  --opening scene-0546 scene-0558 --output "$RUN/crowd"

# 2. Replay the optimization and keep a snapshot after every step
steps=(); for s in $(seq 1 60); do steps+=(--snapshot-step "$s"); done
python -m csmapping evaluate --condition sd --data-root "$DATA" --region-id 008 \
  --initializer-source historical --batch-size 1 --num-iterations 60 \
  --vae-checkpoint "$WEIGHTS/vae-050000.ckpt" --dit-checkpoint "$WEIGHTS/dit-sd-200000.ckpt" \
  --basis "$WEIGHTS/gaussian_basis_4096.pth" "${steps[@]}" --output-dir "$RUN/replay"

# 3. Render over the prepared Region 008 mesh and the two-drive opening cut
python -m csmapping.demo.white.crowd --raw "$RAW" \
  --mesh "$DEMO/region-008/region-008-white-textured.npz" --pair "$DEMO/region-008/pair" \
  --observations "$RUN/crowd/observations.h5" --observation-manifest "$RUN/crowd/observations.json" \
  --replay "$RUN/replay/regions/008.npz" --output "$RUN/crowdsourced.mp4"
```

Add `--width 640 --height 360 --fps 15` for a quick preview. `csmapping.demo.crowd render` draws the same data in a simpler 2D style. `demo/region-008/pair/lead-cut.json` stores the anchor frames that synchronize the two opening drives, and `sensors.json` stores their camera and LiDAR calibration. The renderer reads the original nuScenes `samples` and `sweeps` file names.

In the replay, a step is a completed Adam update. The step-60 snapshot equals the evaluated map, and the Full mIoU of Region 008 rises from 53.79% for the initializer to 70.47%. The released video used the historical cumulative observations, which are in `demo/region-008/observations.h5` and `observations.json`. Pass these two files to step 3 to render the released video exactly. The export of step 1 recomputes them from the prepared scenes. It matches them in the three semantic channels, coverage and supervision mask, and differs by 1 in 37 cells of the background and total count channels.

## Video checks and data terms

The renderers check H.264 Constrained Baseline, yuv420p, no B-frames, faststart, frame count and frame rate, and fully decode the output with FFmpeg. The check record is written next to the video.

The images, LiDAR and HD maps come from [nuScenes](https://www.nuscenes.org/nuscenes) by Motional. Motional allows free non-commercial use. Commercial use needs a license from Motional. The demos are research material and imply no endorsement by Motional. [nuScenes terms of use](https://www.nuscenes.org/terms-of-use)
