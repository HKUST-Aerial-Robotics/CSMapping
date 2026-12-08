# Third-party notices

CSMapping itself is licensed under GPL-3.0-or-later ([LICENSE](LICENSE)). The components below keep their own terms.

## Continuous Dynamic Time Warping (CDTW)

CSMapping uses C++ code from [Mesoptier/trajectory-clustering](https://github.com/Mesoptier/trajectory-clustering), originally published under GPLv3. The source lineage is upstream revision `5bcba0822dbf6072ae9de20e6801afe6a65de9f2`, imported and adapted in CDTW-Library. CSMapping's verified reference version of those adaptations is `fc1551adf41c15f77f0079518c8e9ad5406c50b9`.

Credit for trajectory-clustering goes to Milutin Brankovic, Kevin Buchin, Koen Klaren, André Nusser, Aleksandr Popov, and Sampson Wong. Their implementation accompanies *(k, ℓ)-Medians Clustering of Trajectories Using Continuous Dynamic Time Warping*, ACM SIGSPATIAL 2020, pp. 99–110. [Paper](https://arxiv.org/abs/2012.00464) · [DOI 10.1145/3397536.3422245](https://doi.org/10.1145/3397536.3422245)

The upstream project credits [klcluster SIGSPATIAL19](https://gitlab.com/anusser/klcluster-sigspatial19/) for parts of its Fréchet-distance implementation, clustering framework, and utilities. Credit for that work goes to Kevin Buchin, Anne Driemel, Natasja van de L’Isle, and André Nusser. See *klcluster: Center-based Clustering of Trajectories*, ACM SIGSPATIAL 2019, pp. 496–499. [DOI 10.1145/3347146.3359111](https://doi.org/10.1145/3347146.3359111)

The GPLv3 text is included in [LICENSES/GPL-3.0.txt](LICENSES/GPL-3.0.txt) and [third_party/cdtw/COPYING](third_party/cdtw/COPYING). On 2026-12-01 CSMapping bundled the C++ sources needed for curve-length matching, extracted the matching-range helper, and added a small Python binding for `length_matching`. The original matching algorithm is retained.

## Optional detector reproduction

The detector patches apply to pinned upstream repositories in separate environments. MapTRv2 uses MapTR from Hust Vision Lab under the [MIT license](scripts/detectors/patches/licenses/MapTR-MIT.txt). The MapTracker authors provide their code, data and weights for research use under the [upstream terms](scripts/detectors/patches/licenses/MapTracker-research.txt) and [GPLv3 text](LICENSES/GPL-3.0.txt). The MMCV and MMDetection3D compatibility patches use upstream OpenMMLab code under [Apache License 2.0](scripts/detectors/patches/licenses/OpenMMLab-Apache-2.0.txt). The patch inputs, versions and usage are in the [detector guide](docs/detectors.md).
