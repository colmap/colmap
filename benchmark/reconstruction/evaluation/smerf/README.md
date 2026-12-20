# SMERF COLMAP benchmark

This package contains the undistorted Zip-NeRF / SMERF captures (`alameda`,
`berlin`, `london`, `nyc`) and the MP-SfM overlap splits (`smerf-high`,
`smerf-medium`, `smerf-low`, `smerf-minimal`) for evaluating
structure-from-motion in COLMAP.

The four captures are packaged from the upstream Google Research archives at
`https://storage.googleapis.com/gresearch/refraw360/zipnerf-undistorted/{alameda,berlin,london,nyc}.zip`
with the following size-reducing modifications:

- Only the full-resolution undistorted JPEGs (`images/`) are included, stored
  byte-for-byte unmodified from the upstream archives. The redundant downsampled
  pyramids (`images_2`, `images_4`, `images_8`) are omitted.
- Untriangulated 2D keypoints are stripped from `sparse/0` while keeping all
  cameras, rigs, frames, images, ground-truth poses, 3D points, and triangulated
  2D observations/tracks intact.

The overlap splits (`high`, `medium`, `low`, `minimal`) are defined by image ID
lists in `smerf_manifest.json`, taken verbatim from MP-SfM
(`cvg/mpsfm`, commit `fa49640862391437865b2fd89ca3db3e6948b63b`). Only the four
subsampled split tiers are exposed as benchmark datasets, because the full
captures were reconstructed with COLMAP on all images and therefore serve as
ground truth for the sparser subsets rather than for the full image set itself:

- `smerf-high`: 20 scenes (5 splits per capture; 112–265 images per scene).
- `smerf-medium`: 20 scenes (5 splits per capture; 75–142 images per scene).
- `smerf-low`: 20 scenes (5 splits per capture; 55–106 images per scene).
- `smerf-minimal`: 40 scenes (10 splits per capture; 29–44 images per scene).

## License and Attribution

The Zip-NeRF / SMERF dataset is distributed under the Creative Commons
Attribution 4.0 International license (CC BY 4.0; see `SMERF_LICENSE` in the
release archives and https://smerf-3d.github.io/#data). The MP-SfM split
definitions are distributed under the Apache 2.0 license
(https://github.com/cvg/mpsfm).

Please cite the original papers when publishing results based on this benchmark:

> Jonathan T. Barron et al., "Zip-NeRF: Anti-Aliased Grid-Based Neural Radiance
> Fields," ICCV 2023.
>
> Daniel Duckworth et al., "SMERF: Streamable Memory Efficient Radiance Fields
> for Real-Time Large-Scene Exploration," ACM Transactions on Graphics
> (SIGGRAPH), 2024.
>
> Zador Pataki, Paul-Edouard Sarlin, Johannes L. Schönberger, and Marc
> Pollefeys, "MP-SfM: Monocular Surface Priors for Robust Structure-from-Motion,"
> CVPR 2025.

## Usage

From the COLMAP checkout, download the shared captures once and evaluate any
subset of the four dataset variants:

```bash
python benchmark/reconstruction/download.py --datasets smerf
python benchmark/reconstruction/evaluate.py \
  --datasets smerf-high smerf-medium smerf-low smerf-minimal \
  --colmap_path /path/to/colmap
```
