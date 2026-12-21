# TUM Dynamic SfM Benchmark

This benchmark evaluates Structure-from-Motion under heavy foreground motion
using the 8 Dynamic Objects sequences from the [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
(Freiburg 3 `sitting` and `walking` sequences), with motion-capture ground-truth
camera trajectories.

## Dataset Structure

| Category | Scenes |
|---|---|
| `sitting` | `freiburg3_sitting_halfsphere`, `freiburg3_sitting_rpy`, `freiburg3_sitting_static`, `freiburg3_sitting_xyz` |
| `walking` | `freiburg3_walking_halfsphere`, `freiburg3_walking_rpy`, `freiburg3_walking_static`, `freiburg3_walking_xyz` |

## Packaging Modifications

The COLMAP release archives (`datasets-tum-dynamic-v1`) are derived from the
official TUM RGB-D Freiburg 3 archives (`rgbd_dataset_freiburg3_*.tgz`):

- Keep only RGB images (`rgb/*.png`) unmodified byte-for-byte (dropping depth
  maps and accelerometer logs).
- Interpolate ground-truth `world_from_camera` poses from `groundtruth.txt` to
  exact RGB frame timestamps using linear translation + quaternion SLERP
  interpolation (dropping frames outside the motion-capture span or across gaps
  `> 0.1 s`).
- Subsample every 5th associated frame (`frame_stride = 5`, ~6 Hz from 30 Hz
  video) so scenes have 141–252 frames with non-degenerate baselines for SfM.
- Store the official undistorted Freiburg 3 RGB `PINHOLE` calibration
  (`640x480`, `fx=535.4, fy=539.2, cx=320.1, cy=247.6`) in `scene.json`.

## License & Citation

The TUM RGB-D dataset is licensed under **Creative Commons Attribution 4.0
International (CC BY 4.0)** (`TUM_DYNAMIC_LICENSE`).

```bibtex
@inproceedings{sturm2012iros,
  author    = {J. Sturm and N. Engelhard and F. Endres and W. Burgard and D. Cremers},
  title     = {A Benchmark for the Evaluation of {RGB-D} {SLAM} Systems},
  booktitle = {IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2012},
}
```

## Usage

```bash
cd benchmark/reconstruction
python download.py --datasets tum-dynamic
python evaluate.py --datasets tum-dynamic --run_name default
```
