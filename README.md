<div align="center">

<h1>CSMapping: Scalable Crowdsourced Semantic Mapping with Generative Map Priors for Autonomous Driving</h1>

<p><strong>Accepted for publication in IEEE Transactions on Robotics (T-RO)</strong></p>

<p><a href="docs/CSMapping-Appendix.pdf?raw=true">Appendices A–I (PDF, 8 pages)</a> for the accepted manuscript</p>

<p>
<a href="https://arxiv.org/abs/2512.03510"><img src="https://img.shields.io/badge/arXiv-2512.03510-B31B1B?logo=arxiv&logoColor=white" alt="arXiv"></a>
<a href="https://qiaozhijian.github.io/csmapping/"><img src="https://img.shields.io/badge/Project-Page-2F80ED?logo=googlechrome&logoColor=white" alt="Project page"></a>
<a href="https://huggingface.co/GeorgeJay98/CSMapping"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-FFD21E" alt="Weights on Hugging Face"></a>
<a href="https://huggingface.co/datasets/GeorgeJay98/CSMapping-data"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Data-FFD21E" alt="Data on Hugging Face"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0-3DA639" alt="License: GPL-3.0-or-later"></a>
</p>

<p>
<a href="https://qiaozhijian.github.io/">Zhijian&nbsp;Qiao</a><sup>1*</sup>,
Zehuan&nbsp;Yu<sup>1*</sup>,
Tong&nbsp;Li<sup>1</sup>,
Chih-Chung&nbsp;Chou<sup>3</sup>,
Wenchao&nbsp;Ding<sup>2</sup>,
<a href="https://scholar.google.com.hk/citations?user=u8Q0_xsAAAAJ">Shaojie&nbsp;Shen</a><sup>1&dagger;</sup>
</p>

<p>
<sup>1</sup>HKUST&nbsp;
<sup>2</sup>Fudan&nbsp;University&nbsp;
<sup>3</sup>Zhuoyu&nbsp;Technology
<br>
<sub><sup>*</sup>Equal contribution&nbsp;&nbsp;<sup>&dagger;</sup>Corresponding author</sub>
</p>

<a href="https://huggingface.co/datasets/GeorgeJay98/CSMapping-data/blob/main/demo/crowdsourced.mp4"><img src="docs/assets/crowdsourced.webp" width="100%" alt="Crowdsourced mapping of one nuScenes area from 18 drives"></a>

<sub>Eighteen nuScenes drives through one area in Boston. CSMapping fuses their map detections and refines the map under a prior learned from HD maps. Click for the full video.</sub>

</div>

## About

CSMapping builds semantic maps of crosswalks, lane dividers and road edges from the online map detections of many drives. A latent diffusion model learns what real road layouts look like from HD maps, optionally conditioned on an OpenStreetMap road skeleton (SD map). For each area, CSMapping starts from a classical vector map of the detections and searches the latent space of the prior for the map that best explains them. This keeps the result plausible where the detections are noisy and completes areas that no car observed.

The repository contains:

- **Single-drive mapping** on nuScenes and Argoverse 2 with MapTRv2 or MapTracker detections.
- **Crowdsourced mapping** on nuScenes: training of the map prior with and without SD maps, and evaluation on 224 test areas.
- **Data preparation** from the raw datasets and detector outputs, and the tools that render the demo videos.

## Demo

<a href="https://huggingface.co/datasets/GeorgeJay98/CSMapping-data/blob/main/demo/single-session.mp4"><img src="docs/assets/single-drive.webp" width="100%" alt="Single-drive vector mapping of nuScenes scene-0093"></a>

Single-drive mapping of nuScenes `scene-0093` with MapTracker detections, ending with the stitched detections, the CSMapping vector map and the HD map. The camera images, LiDAR and HD maps come from [nuScenes](https://www.nuscenes.org/) and are used for non-commercial research. [Render the demos](docs/demo.md)

## Getting started

Use Linux with Python 3.11 or 3.12, a C++17 compiler, Eigen 3.3 or later and the Python development headers (on Ubuntu: `build-essential`, `libeigen3-dev`, `python3-dev`). Run all commands from the repository root.

```bash
git clone https://github.com/HKUST-Aerial-Robotics/CSMapping.git CSMapping && cd CSMapping
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128  # match your CUDA runtime
pip install -r requirements.txt
pip install ./third_party/cdtw  # compiles the CDTW curve-matching binding
python -m csmapping --help
```

The [synthetic quick start](docs/smoke-test.md) runs data preparation, single-drive mapping, short training with resume and both crowdsourced evaluations on one GPU without downloading any dataset.

## Weights and data

```bash
pip install -U huggingface_hub
hf download GeorgeJay98/CSMapping --local-dir weights
hf download GeorgeJay98/CSMapping-data --repo-type dataset --include 'processed/v1/*' --local-dir data
python -m csmapping prepare verify --data-root data/processed/v1
```

The data folder holds the prepared drives, test areas, observations, training patches, splits, initial maps and SD-map rasters. Add `--exclude 'processed/v1/patches/*'` if you do not train. Raw nuScenes and Argoverse 2 data are not redistributed; get them from the [nuScenes](https://www.nuscenes.org/download) and [Argoverse 2](https://www.argoverse.org/av2.html) sites if you prepare data from scratch.

## Usage

```bash
# Single-drive mapping: one vector map per drive, with per-frame scores
python -m csmapping single-session --data-root data/processed/v1 --dataset nuscenes --detector maptrv2 \
  --geometry simple --output-dir runs/single

# Crowdsourced evaluation with the released weights
python -m csmapping evaluate --condition sd --data-root data/processed/v1 --initializer-source historical \
  --vae-checkpoint weights/frozen/vae-050000.ckpt --dit-checkpoint weights/frozen/dit-sd-200000.ckpt \
  --basis weights/frozen/gaussian_basis_4096.pth --num-iterations 60 --batch-size 1 --threshold 0.5 \
  --output-dir runs/eval-sd

# Training the map prior
python -m csmapping train --stage vae --condition none --data-root data/processed/v1 --output-dir runs/vae --gpus 8
python -m csmapping train --stage dit --condition sd --data-root data/processed/v1 \
  --vae-checkpoint runs/vae/checkpoints/last.ckpt --output-dir runs/dit-sd --gpus 8
```

`--dataset` takes `nuscenes` or `av2` and `--detector` takes `maptrv2` or `maptracker`. `--geometry paper` reproduces the paper's single-drive table; `simple` adds a lighter post-processing that scores slightly higher. Use `--condition none` for the prior without SD maps. The [run guide](docs/reproduction.md) covers data preparation from raw datasets, sharded evaluation and the frozen-protocol check; the [detector guide](docs/detectors.md) covers rerunning MapTRv2 and MapTracker.

## License

The code is released under GPL-3.0-or-later ([LICENSE](LICENSE)). The bundled CDTW sources keep their GPLv3 terms, and the detector patches in `scripts/detectors/patches/` follow their upstream terms (MapTR: MIT, MapTracker: research use, OpenMMLab: Apache-2.0); see the [third-party notices](THIRD_PARTY_NOTICES.md). The released weights and data are derived from nuScenes, Argoverse 2 and OpenStreetMap and are for non-commercial use under CC BY-NC-SA 4.0; the OpenStreetMap-derived parts also follow the ODbL.

## Citation

```bibtex
@article{qiao_csmapping,
  title   = {{CSMapping}: Scalable Crowdsourced Semantic Mapping with Generative Map Priors for Autonomous Driving},
  author  = {Qiao, Zhijian and Yu, Zehuan and Li, Tong and Chou, Chih-Chung and Ding, Wenchao and Shen, Shaojie},
  journal = {IEEE Transactions on Robotics},
  note    = {Accepted for publication},
  url     = {https://arxiv.org/abs/2512.03510}
}
```
