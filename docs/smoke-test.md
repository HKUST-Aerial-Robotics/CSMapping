# Synthetic quick start

The fixture is generated locally and models a small nuScenes-style intersection and one AV2-style drive. It creates three independent preparation recipes, three nuScenes sessions with 36 observations in one region, one AV2 log, and an HD/SD map for patch extraction. It contains no original sensor data, third-party map features, or pretrained weights. Use [the installation guide](reproduction.md#install) and a CUDA-enabled PyTorch build for the one-GPU example.

## Prepare and fit

```bash
export SMOKE="$PWD/runs/quick-start"
python scripts/make_smoke_inputs.py "$SMOKE/inputs"
for recipe in nuscenes-single av2-single nuscenes-crowdsourced; do
  plan="$SMOKE/inputs/prepare-$recipe.toml"
  derived="$SMOKE/$recipe"
  python -m csmapping prepare pipeline --data-root "$derived" --config "$plan" --check
  python -m csmapping prepare pipeline --data-root "$derived" --config "$plan"
  python -m csmapping prepare pipeline --data-root "$derived" --config "$plan"
  python -m csmapping prepare verify --data-root "$derived"
done

for dataset in nuscenes av2; do
  python -m csmapping single-session --data-root "$SMOKE/$dataset-single" \
    --dataset "$dataset" --detector maptrv2 --limit 1 \
    --output-dir "$SMOKE/maps-$dataset"
done
```

The fixture uses reduced region-density thresholds and a six-patch validation set. The second preparation command should report that each stage already has verified outputs. Each single-session run should produce one map in `maps.json` and frame-weighted scores in `metrics.json`. To run the fixture again from scratch, use a new `SMOKE` directory.

## Short training, resume and evaluation

Train one step of VAE and one step of each DiT, then restore each DiT and advance it to step 2. Use batch size 2 throughout.

```bash
data="$SMOKE/nuscenes-crowdsourced"
python -m csmapping train --data-root "$data" --stage vae --condition none \
  --gpus 1 --global-batch-size 2 --max-steps 1 --num-workers 0 \
  --limit-train-samples 4 --limit-val-samples 2 --output-dir "$SMOKE/vae"
vae="$SMOKE/vae/checkpoints/last.ckpt"

for condition in sd none; do
  first="$SMOKE/dit-$condition"
  resume="$SMOKE/resume-$condition"
  python -m csmapping train --data-root "$data" --stage dit --condition "$condition" \
    --vae-checkpoint "$vae" --gpus 1 --global-batch-size 2 --max-steps 1 --num-workers 0 \
    --limit-train-samples 4 --limit-val-samples 2 --output-dir "$first"
  python -m csmapping train --data-root "$data" --stage dit --condition "$condition" \
    --vae-checkpoint "$vae" --gpus 1 --global-batch-size 2 --max-steps 2 --num-workers 0 \
    --limit-train-samples 4 --limit-val-samples 2 --resume "$first/checkpoints/last.ckpt" \
    --output-dir "$resume"

  basis_args=()
  if [[ $condition == none ]]; then basis_args=(--basis "$SMOKE/eval-sd/gaussian-basis.pt"); fi
  python -m csmapping evaluate --condition "$condition" --data-root "$data" \
    --initializer-source recomputed --vae-checkpoint "$vae" \
    --dit-checkpoint "$resume/checkpoints/last.ckpt" \
    --batch-size 1 --num-iterations 60 --region-id 000 "${basis_args[@]}" \
    --output-dir "$SMOKE/eval-$condition"
done
```

The SD evaluation generates a basis for this diagnostic, then the second condition reuses it. Each evaluation writes `regions/000.npz`, the per-region CSV and the metrics summary. The synthetic scores reflect only the fixture and short training schedule. The released protocol uses the frozen dataset, split, checkpoints and basis identified in [the reproduction guide](reproduction.md#frozen-paper-protocol-regression).
