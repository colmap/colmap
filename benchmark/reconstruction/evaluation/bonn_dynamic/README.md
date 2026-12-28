# Bonn Dynamic SfM Benchmark

This benchmark evaluates Structure-from-Motion in highly dynamic indoor
environments using the 8 standard evaluation sequences from the
[Bonn RGB-D Dynamic Dataset](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/),
with OptiTrack Prime 13 motion-capture ground-truth camera trajectories.

## Dataset Structure

| Category | Scenes |
|---|---|
| `balloon` | `balloon`, `balloon2` |
| `crowd` | `crowd`, `crowd2` |
| `moving_nonobstructing_box` | `moving_nonobstructing_box`, `moving_nonobstructing_box2` |
| `person_tracking` | `person_tracking`, `person_tracking2` |

## Packaging Modifications

The COLMAP release archives (`datasets-bonn-dynamic-v1`) are derived from the
official University of Bonn RGB-D Dynamic archives (`rgbd_bonn_*.zip`):

- Keep only RGB images (`rgb/*.png`) unmodified byte-for-byte (dropping depth
  maps).
- Interpolate ground-truth poses from `groundtruth.txt` to exact RGB frame
  timestamps using linear translation + quaternion SLERP interpolation
  (dropping frames outside the motion-capture span or across gaps `> 0.1 s`),
  and apply the official Bonn marker-to-optical-camera hand-eye transform
  `T_world_from_camera = T_ros @ T_gt @ T_ros @ Polar(T_m)` (from
  `compute_global_transformation.py`, with `T_m`'s 3x3 block polar-projected to
  exact `SO(3)`) so `poses.txt` stores optical camera `world_from_camera` poses.
- Subsample every 5th associated frame (`frame_stride = 5`, ~6 Hz from 30 Hz
  video) so scenes have 88–187 frames with non-degenerate baselines for SfM.
- Store the official RGB camera `OPENCV` calibration (`640x480`,
  `fx=542.822841, fy=542.576870, cx=315.593520, cy=237.756098`,
  `k1=0.039903, k2=-0.099343, p1=-0.000730, p2=-0.000144`) in `scene.json`.

## Ground-Truth Accuracy Notes

Even after applying the official `T_m` marker-to-camera hand-eye calibration,
clean Bonn Dynamic scenes exhibit `~0.6°–0.8°` pairwise median rotation
residuals against COLMAP (including a consistent `~0.9°` hand-eye offset).
Consequently, fine relative pose thresholds (`AUC@0.5°`, `AUC@1.0°`) are
noise-floor-limited; prefer `AUC@5.0°` / `AUC@10.0°` and
`--error_type absolute_auc` when comparing high-accuracy SfM methods.

## Attribution & Citation

The Bonn RGB-D Dynamic Dataset is published by the Photogrammetry & Robotics Lab
at the University of Bonn (see https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/).

```bibtex
@inproceedings{palazzolo2019iros,
  author    = {E. Palazzolo and J. Behley and P. Lottes and P. Gigu{\`e}re and C. Stachniss},
  title     = {{ReFusion}: 3D Reconstruction in Dynamic Environments for {RGB-D} Cameras Exploiting Residuals},
  booktitle = {IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2019},
}
```

## Usage

```bash
cd benchmark/reconstruction
python download.py --datasets bonn-dynamic
python evaluate.py --datasets bonn-dynamic --colmap_path /path/to/colmap --run_name default
```
