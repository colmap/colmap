# SPDX-License-Identifier: BSD-3-Clause

import argparse
import collections
import copy
import ctypes
import dataclasses
import datetime
import functools
import hashlib
import itertools
import math
import multiprocessing
import pickle
import platform
import shutil
import signal
import subprocess
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

import pycolmap
from pycolmap import panorama

from .covisibility import filter_covisibility  # noqa: F401
from .geometry import normalize_vec, vec_angular_dist_deg  # noqa: F401

# Sentinel GT component id in image_name_to_component marking an outlier image
# that does not belong to any GT reconstruction. Outliers are never part of a
# GT edge (relative metric) or a GT component (absolute metric).
OUTLIER_COMPONENT_ID = -1

_PR_SET_PDEATHSIG = 1
_LIBC = (
    ctypes.CDLL("libc.so.6", use_errno=True)
    if platform.system() == "Linux"
    else None
)


def sha256(path: Path) -> str:
    """Returns the SHA256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as fid:
        while chunk := fid.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _set_pdeathsig() -> None:
    """preexec_fn: ensure child process is killed if parent dies."""
    if _LIBC is not None:
        _LIBC.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)


def _init_pool_worker() -> None:
    """Pool initializer: ignore SIGINT in workers so the main process
    handles KeyboardInterrupt and terminates the pool cleanly."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _run_with_log(
    cmd: list, log_path: Path, check: bool = True, **kwargs: Any
) -> int:
    """Run a subprocess, redirecting stdout+stderr to log_path (overwrite).

    Uses preexec_fn=_set_pdeathsig on Linux so children die with their parent.
    preexec_fn is unavailable on Windows, and PR_SET_PDEATHSIG is
    Linux-specific. Raises CalledProcessError on non-zero exit when check=True.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "wb") as fh:
        runner = subprocess.check_call if check else subprocess.call
        popen_kwargs = dict(stdout=fh, stderr=subprocess.STDOUT, **kwargs)
        if platform.system() != "Windows":
            popen_kwargs["preexec_fn"] = _set_pdeathsig
        return runner(cmd, **popen_kwargs)


@dataclasses.dataclass(kw_only=True)
class SceneInfo:
    # Dataset name.
    dataset: str
    # Category name.
    category: str
    # Scene name.
    scene: str
    # Number of input images in the scene.
    num_images: int
    # Path to the workspace directory in the run directory.
    workspace_path: Path
    # Path to the input images.
    image_path: Path
    # Path to the ground-truth sparse reconstruction.
    sparse_gt_path: Path
    # Whether the dataset has camera priors.
    has_camera_priors: bool
    # Image name prefixes of the cameras of a multi-camera rig, starting with
    # the reference camera. Images with the same name after their prefix are
    # grouped into a frame. Only used with camera priors, in which case the
    # rig extrinsics are also derived from the GT.
    rig_image_prefixes: list[str] = dataclasses.field(default_factory=list)
    # Whether to keep the camera priors fixed during mapping instead of
    # refining them.
    fix_camera_priors: bool = False
    # Additional arguments for the COLMAP reconstruction command.
    colmap_extra_args: list[str | Path] | None
    # Reconstruction backend. The default uses automatic_reconstructor.
    reconstruction_backend: str = "automatic"
    # Subdirectory below workspace_path containing models to evaluate.
    reconstruction_subdir: str = "sparse"
    covisibility_path: Path | None = None
    covisibility_min_shared_points: int | None = None
    # Maps image name -> ground-truth component id. Images sharing an id
    # belong to the same GT reconstruction (this defines the GT edge set for
    # the relative metric and the component for the absolute metric). Empty
    # means the scene ships a single GT reconstruction; process_scene then
    # materializes a default {name: 0 for every sparse_gt image}. This is the
    # case for all current datasets that ship one GT model per scene.
    image_name_to_component: dict[str, int] = dataclasses.field(
        default_factory=dict
    )
    # Optional per-image GT depths (image name -> median positive depth in GT
    # pose units) for the scale-free parallax guard. When empty,
    # compute_image_depths() derives them from sparse_gt's triangulated 3D
    # points; scene_depth serves as an optional scalar fallback.
    image_depths: dict[str, float] = dataclasses.field(default_factory=dict)
    scene_depth: float | None = None


@dataclasses.dataclass(kw_only=True)
class SceneResult:
    # Scene information for which the result was computed.
    scene_info: SceneInfo
    # Flat list of errors.
    errors: npt.NDArray[np.floating]
    # Number of images in the scene.
    num_images: int
    # Number of registered images in the scene (over all components).
    num_reg_images: int
    # Number of components in the scene.
    num_components: int
    # Number of images in the largest component.
    largest_component: int
    # Share of GT pairs whose translation direction was scored (relative
    # metrics only; NaN for absolute metrics or when no GT pairs exist).
    direction_scored: float = float("nan")
    # Number of ordered GT pairs (weights direction_scored in pooled __all__).
    num_gt_pairs: int = 0


@dataclasses.dataclass(kw_only=True)
class Metrics:
    # Recall at specified error thresholds.
    recalls: npt.NDArray[np.floating]
    # Area under the curve (AUC) scores at specified error thresholds.
    aucs: npt.NDArray[np.floating]
    error_thresholds: npt.NDArray[np.floating]
    error_type: str
    # Number of images in the scene.
    num_images: int
    # Number of registered images in the scene (over all components).
    num_reg_images: int
    # Number of components in the scene.
    num_components: int
    # Number of images in the largest component.
    largest_component: int
    # Raw errors that produced aucs/recalls. Empty for entries (like __avg__)
    # where no underlying error pool exists. Retained so higher-level summaries
    # (per-dataset, overall) can recompute pooled __all__ statistics.
    errors: npt.NDArray[np.floating] = dataclasses.field(
        default_factory=lambda: np.array([])
    )
    # Ground-truth position accuracy in meters (used as min_error for absolute
    # AUC and to flag noise-floor-limited absolute thresholds).
    position_accuracy_gt: float = 0.0
    # Ground-truth rotation accuracy in degrees (used to flag
    # noise-floor-limited relative thresholds).
    rotation_accuracy_gt: float = 0.0
    # Share of GT pairs whose translation direction was scored (relative
    # metrics only; NaN for absolute metrics or legacy reports).
    direction_scored: float = float("nan")
    # Number of ordered GT pairs (weights direction_scored in pooled __all__).
    num_gt_pairs: int = 0


MetricsByScene = dict[str, Metrics]
MetricsByCatByScene = dict[str, MetricsByScene]
MetricsByDatasetByCatByScene = dict[str, MetricsByCatByScene]

# Identifies one scene across reports: (dataset, category, scene).
SceneKey = tuple[str, str, str]


class Dataset(ABC):
    def __init__(
        self,
        data_path: Path,
        categories: list[str],
        scenes: Sequence[str | Path],
        run_path: Path,
        run_name: str,
    ) -> None:
        self.data_path = data_path
        self.categories = categories
        self.scenes = scenes
        self.run_path = run_path
        self.run_name = run_name

    @property
    @abstractmethod
    def position_accuracy_gt(self) -> float:
        """Ground-truth position accuracy in meters."""
        pass

    @property
    @abstractmethod
    def rotation_accuracy_gt(self) -> float:
        """Ground-truth rotation accuracy in degrees."""
        pass

    @property
    @abstractmethod
    def supports_covisibility_filtering(self) -> bool:
        """Whether the GT reconstruction can drive covisibility filtering.

        The frustum/track-based filter needs a GT reconstruction with real
        intrinsics (and ideally 3D points) in a shared gauge. Datasets whose GT
        lacks these (e.g. IMC2025 with placeholder cameras) must return False
        so process_scene does not pass their GT to the filter.
        """
        pass

    @abstractmethod
    def list_scenes(self) -> list[SceneInfo]:
        """List all scenes to evaluate."""
        pass

    @abstractmethod
    def prepare_scene(self, scene_info: SceneInfo) -> None:
        """Prepare the scene for reconstruction."""
        pass


class _PhaseTracker:
    """Worker-side helper that publishes the current phase for a scene to a
    shared dict. No-op when status_dict is None."""

    def __init__(self, status_dict: Any = None, scene_key: str = "") -> None:
        self._dict = status_dict
        self._key = scene_key

    def set(self, phase: str) -> None:
        if self._dict is not None:
            self._dict[self._key] = phase


def _scene_key(scene_info: SceneInfo) -> str:
    return f"{scene_info.dataset}/{scene_info.category}/{scene_info.scene}"


def _run_progress_monitor(
    status_dict: Any, total: int, stop_event: threading.Event
) -> None:
    """Render a live progress display of in-flight scenes until stop_event is
    set. Counts entries marked "done" toward overall completion; everything
    else is shown as an in-progress task with a spinner and elapsed time."""
    from rich.console import Group
    from rich.live import Live
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeElapsedColumn,
    )

    overall = Progress(
        TextColumn("[bold]Scenes[/bold]"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
    )
    scenes = Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        TextColumn("[cyan]{task.fields[phase]:>14}[/cyan]"),
        TimeElapsedColumn(),
    )
    overall_task = overall.add_task("scenes", total=total)
    scene_tasks: dict[str, int] = {}

    def refresh() -> None:
        snapshot = dict(status_dict)
        done = sum(1 for v in snapshot.values() if v == "finished")
        overall.update(overall_task, completed=done)
        in_progress = {k: v for k, v in snapshot.items() if v != "finished"}
        for key in list(scene_tasks):
            if key not in in_progress:
                scenes.remove_task(scene_tasks.pop(key))
        for key, phase in in_progress.items():
            if key in scene_tasks:
                scenes.update(scene_tasks[key], phase=phase)
            else:
                scene_tasks[key] = scenes.add_task(key, total=None, phase=phase)

    with Live(Group(overall, scenes), refresh_per_second=4):
        while not stop_event.is_set():
            refresh()
            stop_event.wait(0.5)
        refresh()


def filter_smallest_scenes_per_category(
    scene_infos: list[SceneInfo], num_scenes: int
) -> list[SceneInfo]:
    """Keep only the `num_scenes` smallest scenes (by num_images) per category,
    preserving the original order."""
    indices_by_category: dict[str, list[int]] = collections.defaultdict(list)
    for i, scene_info in enumerate(scene_infos):
        indices_by_category[scene_info.category].append(i)

    keep: set[int] = set()
    for indices in indices_by_category.values():
        smallest = sorted(indices, key=lambda i: scene_infos[i].num_images)[
            :num_scenes
        ]
        keep.update(smallest)

    return [scene_infos[i] for i in sorted(keep)]


def parse_args(description: str | None = None) -> argparse.Namespace:
    datetime_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data_path", default=Path(__file__).parent.parent / "data", type=Path
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["eth3d-undistorted", "blended-mvs", "imc2023", "imc2024"],
        help="Datasets to evaluate by name. eth3d-undistorted uses the DSLR "
        "JPEGs undistorted to a single centered pinhole camera and the "
        "official undistorted rig images, eth3d-undistorted-legacy the "
        "official undistorted DSLR images, and eth3d-distorted the distorted "
        "DSLR JPEGs.",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=[],
        help="Categories to evaluate, if empty all categories are evaluated.",
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=[],
        help="Scenes to evaluate, if empty all scenes are evaluated.",
    )
    parser.add_argument(
        "--progress",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="Show a live progress display of in-flight scenes "
        "(default: enabled when stdout is a TTY).",
    )
    parser.add_argument(
        "--fast",
        default=False,
        action="store_true",
        help="Fast mode: only evaluate the N smallest scenes per category, "
        "where N is set by --fast_num_scenes.",
    )
    parser.add_argument(
        "--fast_num_scenes",
        type=int,
        default=1,
        help="Number of smallest scenes per category to evaluate in --fast "
        "mode.",
    )
    parser.add_argument(
        "--run_path", default=Path(__file__).parent.parent / "runs", type=Path
    )
    parser.add_argument("--run_name", default=datetime_str)
    parser.add_argument(
        "--report_name",
        default=f"report-{datetime_str}",
        help="Report file stem, without the .pkl suffix. With "
        "--seeds/--num_seeds it is the stem of every run, which are written "
        "as <report_name>_s<seed>.pkl; compare.py reads that naming back via "
        "--report_a_path_prefix/--report_b_path_prefix.",
    )
    parser.add_argument(
        "--overwrite_database", default=False, action="store_true"
    )
    parser.add_argument(
        "--overwrite_matches", default=False, action="store_true"
    )
    parser.add_argument(
        "--overwrite_two_view_geometries",
        default=False,
        action="store_true",
        help="Clear two-view geometries (inlier matches) but keep raw matches, "
        "so geometric verification is recomputed from the cached matches. "
        "Useful for re-tuning geometric verification without re-matching.",
    )
    parser.add_argument(
        "--overwrite_reconstruction", default=False, action="store_true"
    )
    parser.add_argument(
        "--overwrite_alignment", default=False, action="store_true"
    )
    parser.add_argument("--colmap_path", required=True)
    parser.add_argument("--use_gpu", default=True, action="store_true")
    parser.add_argument("--use_cpu", dest="use_gpu", action="store_false")
    parser.add_argument(
        "--num_threads",
        type=int,
        default=-1,
        help=(
            "Total number of threads to use across all parallel scenes. "
            "Defaults to 2x the number of logical CPU cores (-1)."
        ),
    )
    parser.add_argument(
        "--num_parallel_scenes",
        type=int,
        default=-1,
        help=(
            "Number of scenes to reconstruct in parallel. "
            "Defaults to max(1, num_threads // 4) (-1)."
        ),
    )
    parser.add_argument(
        "--threads_per_scene",
        type=int,
        default=-1,
        help=(
            "Override the number of threads used within each scene. "
            "Defaults to num_threads // num_parallel_scenes (-1). Set to 1 "
            "for reproducible runs: RANSAC seeds per thread as "
            "random_seed + omp_get_thread_num(), so with a fixed --random_seed "
            "only single-threaded scenes are deterministic (required for "
            "paired common-random-number A/B comparison)."
        ),
    )
    parser.add_argument(
        "--gpu_index",
        type=str,
        default="-1",
        help="GPU indices to use for reconstruction. "
        "Use '-1' to auto-detect and use all available GPUs. "
        "Use comma-separated indices like '0,1,2' to specify exact GPUs.",
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=-1,
        help="Random seed forwarded to colmap's automatic_reconstructor "
        "(two-view RANSAC + mapper). -1 (default) uses a nondeterministic "
        "random device, matching prior harness behavior. Fix it to a "
        "non-negative value for reproducible / paired A-B runs.",
    )
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Run the evaluation once per seed, writing "
        "<report_name>_s<seed>.pkl each time, to measure run-to-run spread. "
        "Mutually exclusive with --random_seed.",
    )
    seed_group.add_argument(
        "--num_seeds",
        type=int,
        default=None,
        help="Shorthand for --seeds 0 1 ... N-1.",
    )
    parser.add_argument(
        "--feature",
        default="sift",
        choices=["sift", "aliked", "loma", "loma128", "flexglue"],
    )
    parser.add_argument(
        "--mapper",
        default="incremental",
        choices=["incremental", "hierarchical", "global"],
    )
    parser.add_argument(
        "--quality", default="high", choices=["low", "medium", "high"]
    )
    parser.add_argument(
        "--max_num_features",
        type=int,
        default=-1,
        help="Maximum number of features per image (non-positive: default of "
        "the feature type and quality).",
    )
    parser.add_argument(
        "--uncalibrated",
        default=False,
        action="store_true",
        help="Whether to evaluate the setting of uncalibrated input cameras, "
        "even if normal setting for the dataset contains calibrated inputs. "
        "This is useful for evaluating the performance of self-calibration.",
    )
    parser.add_argument(
        "--single_view_calibration",
        default=False,
        action="store_true",
        help="Whether to run learned single-view calibration after "
        "feature extraction, replacing EXIF-based intrinsics before matching "
        "and mapping.",
    )
    parser.add_argument(
        "--filter_covisibility",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Filter out non-covisible image pairs based on GT camera poses. "
        "Use --no-filter_covisibility to disable.",
    )
    parser.add_argument(
        "--covisibility_frustum_near",
        type=float,
        default=None,
        help="Near plane for frustum co-visibility check. "
        "Auto-detected from GT points if not specified.",
    )
    parser.add_argument(
        "--covisibility_frustum_far",
        type=float,
        default=None,
        help="Far plane for frustum co-visibility check. "
        "Auto-detected from GT points if not specified.",
    )
    parser.add_argument(
        "--covisibility_max_viewing_angle",
        type=float,
        default=120.0,
        help="Maximum viewing angle in degrees for co-visibility check.",
    )
    parser.add_argument(
        "--covisibility_min_shared_points",
        type=int,
        default=5,
        help="Minimum number of shared GT 3D points for two images to be "
        "considered covisible. If GT tracks are available and this is > 0, "
        "track-based covisibility is preferred over frustum-based checking.",
    )
    parser.add_argument(
        "--error_type",
        default="relative_auc",
        choices=[
            "relative_auc",
            "absolute_auc",
            "relative_recall",
            "absolute_recall",
        ],
        help="Whether to evaluate relative pairwise pose errors in angular "
        "distance or absolute pose errors through GT alignment.",
    )
    parser.add_argument(
        "--rel_error_thresholds",
        type=float,
        nargs="+",
        default=[0.5, 1, 5, 10],
        help="Evaluation thresholds in degrees.",
    )
    parser.add_argument(
        "--abs_error_thresholds",
        type=float,
        nargs="+",
        default=[0.02, 0.05, 0.2, 0.5],
        help="Evaluation thresholds in meters.",
    )
    parser.add_argument(
        "--min_parallax_deg",
        type=float,
        default=0.5,
        help="Minimum GT parallax angle in degrees (baseline / min(d_i, d_j)) "
        "below which a pair is scored on rotation only (dt=0). Set to 0 to "
        "disable the parallax guard and use only dataset.position_accuracy_gt.",
    )
    args = parser.parse_args()
    if not math.isfinite(args.min_parallax_deg) or not (
        0.0 <= args.min_parallax_deg < 90.0
    ):
        parser.error("--min_parallax_deg must be finite and in [0, 90)")
    args.colmap_path = Path(args.colmap_path).resolve()
    # Child processes run inside each scene's workspace, not the caller's cwd.
    args.data_path = args.data_path.resolve()
    args.run_path = args.run_path.resolve()
    if args.num_seeds is not None:
        if args.num_seeds <= 0:
            parser.error("--num_seeds must be > 0")
        args.seeds = list(range(args.num_seeds))
    if args.seeds is not None:
        if args.random_seed >= 0:
            parser.error(
                "--random_seed sets the seed of a single run; use "
                "--seeds/--num_seeds to run once per seed"
            )
        if any(seed < 0 for seed in args.seeds):
            parser.error("--seeds must be non-negative")
    # Names the flag the user actually passed, so the non-determinism warning
    # does not point at --random_seed during a --seeds/--num_seeds run.
    args.seed_flag = "--seeds" if args.seeds is not None else "--random_seed"
    if args.fast and args.fast_num_scenes <= 0:
        parser.error("--fast_num_scenes must be > 0 when --fast is set")
    if args.progress is None:
        args.progress = sys.stdout.isatty()
    if args.num_threads <= 0:
        args.num_threads = 2 * multiprocessing.cpu_count()
    if args.num_parallel_scenes <= 0:
        args.num_parallel_scenes = max(1, args.num_threads // 4)
    if args.overwrite_database:
        pycolmap.logging.info(
            "Overwriting database also overwrites reconstruction"
        )
        args.overwrite_reconstruction = True
    if args.overwrite_matches:
        pycolmap.logging.info(
            "Overwriting matches also overwrites reconstruction"
        )
        args.overwrite_reconstruction = True
    if args.overwrite_two_view_geometries:
        pycolmap.logging.info(
            "Overwriting two-view geometries also overwrites reconstruction"
        )
        args.overwrite_reconstruction = True
    if args.overwrite_reconstruction:
        pycolmap.logging.info(
            "Overwriting reconstruction also overwrites alignment"
        )
        args.overwrite_alignment = True
    return args


def set_cameras_from_gt(
    database_path: Path,
    camera_priors_sparse_gt: pycolmap.Reconstruction,
    rig_image_prefixes: Sequence[str] = (),
) -> None:
    """Sets the cameras of all images and their sharing from GT.

    Instead of the camera sharing guessed by COLMAP during feature extraction,
    every image is assigned to a copy of its GT camera. The rigs and frames are
    then rewritten by apply_rig_config: a rig of GT cameras if
    rig_image_prefixes is set (see SceneInfo), with its extrinsics derived from
    the GT poses, and trivial rigs and frames otherwise.
    """
    pycolmap.logging.info("Setting prior cameras and their sharing from GT")

    gt_camera_ids = {
        image.name: image.camera_id
        for image in camera_priors_sparse_gt.images.values()
    }
    # Batch the many updates into one transaction.
    with (
        pycolmap.Database.open(str(database_path)) as database,
        pycolmap.DatabaseTransaction(database),
    ):
        images = database.read_all_images()
        missing = [
            image.name for image in images if image.name not in gt_camera_ids
        ]
        if missing:
            raise ValueError(f"Images do not exist in GT: {missing}")
        pose_priors = database.read_all_pose_priors()

        database.clear_cameras()
        camera_ids = {}
        for gt_camera_id in sorted(
            {gt_camera_ids[image.name] for image in images}
        ):
            camera = copy.copy(camera_priors_sparse_gt.cameras[gt_camera_id])
            camera.source = pycolmap.CameraSource.USER
            camera_ids[gt_camera_id] = database.write_camera(camera)

        data_ids = {}
        for image in images:
            # Drop the frame of the image, which no longer contains its new
            # data ID until apply_rig_config rewrites the frames below.
            updated_image = pycolmap.Image(
                name=image.name,
                camera_id=camera_ids[gt_camera_ids[image.name]],
                image_id=image.image_id,
            )
            database.update_image(updated_image)
            data_ids[image.image_id] = updated_image.data_id

        # Pose priors refer to their image together with its camera.
        for pose_prior in pose_priors:
            pose_prior.corr_data_id = data_ids[pose_prior.corr_data_id.id]
            database.update_pose_prior(pose_prior)

        rig_configs, rig_sparse_gt = [], None
        if rig_image_prefixes:
            rig_config = pycolmap.RigConfig()
            rig_config.cameras = [
                pycolmap.RigConfigCamera(
                    image_prefix=image_prefix, ref_sensor=i == 0
                )
                for i, image_prefix in enumerate(rig_image_prefixes)
            ]
            rig_configs.append(rig_config)
            # The rig extrinsics are derived from the GT, whose rigs and frames
            # are then also overwritten, so pass a copy of the GT.
            # apply_rig_config also writes its cameras, which must keep the
            # USER source of the cameras written above.
            rig_sparse_gt = pycolmap.Reconstruction(camera_priors_sparse_gt)
            for camera in rig_sparse_gt.cameras.values():
                camera.source = pycolmap.CameraSource.USER
        pycolmap.apply_rig_config(rig_configs, database, rig_sparse_gt)


def colmap_reconstruction(
    args: argparse.Namespace,
    scene_info: SceneInfo,
    camera_priors_sparse_gt: pycolmap.Reconstruction | None = None,
    covisibility_sparse_gt: pycolmap.Reconstruction | None = None,
    num_threads: int = 1,
    gpu_index: str = "-1",
    phase_tracker: _PhaseTracker | None = None,
) -> None:
    phase_tracker = phase_tracker or _PhaseTracker()
    workspace_path = scene_info.workspace_path
    image_path = scene_info.image_path
    workspace_path.mkdir(parents=True, exist_ok=True)

    database_path = workspace_path / "database.db"
    if args.overwrite_database and database_path.exists():
        database_path.unlink()

    sparse_path = workspace_path / "sparse"
    if args.overwrite_reconstruction and sparse_path.exists():
        shutil.rmtree(sparse_path)

    if sparse_path.exists():
        pycolmap.logging.info("Skipping reconstruction, as it already exists")
        return

    # Clearing matches also clears two-view geometries, so there is no need to
    # clear the latter separately when both flags are set.
    if args.overwrite_matches:
        cleaner_type = "matches"
    elif args.overwrite_two_view_geometries:
        cleaner_type = "two_view_geometries"
    else:
        cleaner_type = None
    if cleaner_type is not None:
        subprocess.check_call(
            [
                args.colmap_path,
                "database_cleaner",
                "--database_path",
                database_path,
                "--type",
                cleaner_type,
            ],
            cwd=workspace_path,
            preexec_fn=(
                _set_pdeathsig if platform.system() != "Windows" else None
            ),
        )

    # TODO: Expose automatic reconstruction through pycolmap bindings instead
    # of using the command line interface. One blocker for this is that we
    # currently do not produce CUDA enabled pycolmap packages.
    colmap_args = [
        args.colmap_path,
        "automatic_reconstructor",
        "--image_path",
        image_path,
        "--workspace_path",
        workspace_path,
        "--use_gpu",
        "1" if args.use_gpu else "0",
        "--gpu_index",
        gpu_index,
        "--num_threads",
        str(num_threads),
        "--random_seed",
        str(args.random_seed),
        "--feature",
        args.feature,
        "--mapper",
        args.mapper,
        "--quality",
        args.quality,
    ]
    if args.max_num_features > 0:
        colmap_args += ["--max_num_features", str(args.max_num_features)]

    # Learned calibration runs in the extraction step: the automatic
    # reconstructor runs extraction and calibration sequentially in one
    # process, so intrinsics are replaced before matching and mapping. It is
    # intentionally not passed to the matching/sparse steps below, which would
    # otherwise recalibrate every time they run.
    extraction_args = [
        "--extraction",
        "1",
        "--matching",
        "0",
        "--sparse",
        "0",
        "--dense",
        "0",
    ]
    if args.single_view_calibration:
        extraction_args += ["--single_view_calibration", "1"]

    phase_tracker.set("extraction")
    _run_with_log(
        colmap_args + (scene_info.colmap_extra_args or []) + extraction_args,
        workspace_path / "extraction.log",
        cwd=workspace_path,
    )

    if camera_priors_sparse_gt is not None:
        set_cameras_from_gt(
            database_path,
            camera_priors_sparse_gt,
            scene_info.rig_image_prefixes,
        )

    phase_tracker.set("matching")
    _run_with_log(
        colmap_args
        + (scene_info.colmap_extra_args or [])
        + [
            "--extraction",
            "0",
            "--matching",
            "1",
            "--sparse",
            "0",
            "--dense",
            "0",
        ],
        workspace_path / "matching.log",
        cwd=workspace_path,
    )

    if covisibility_sparse_gt is not None:
        min_shared_points = (
            scene_info.covisibility_min_shared_points
            if scene_info.covisibility_min_shared_points is not None
            else args.covisibility_min_shared_points
        )
        filter_covisibility(
            database_path,
            covisibility_sparse_gt,
            args.covisibility_frustum_near,
            args.covisibility_frustum_far,
            args.covisibility_max_viewing_angle,
            min_shared_points,
        )

    sparse_args = [
        "--extraction",
        "0",
        "--matching",
        "0",
        "--sparse",
        "1",
        "--dense",
        "0",
    ]
    if camera_priors_sparse_gt is not None and scene_info.fix_camera_priors:
        sparse_args += ["--refine_intrinsics", "0"]

    # Decouple matching from sparse reconstruction, because matching will
    # initialize an OpenGL context and Mac on Apple silicon tends to assign GUI
    # applications to the low efficiency cores but we want to use the
    # performance cores.
    phase_tracker.set("reconstruction")
    _run_with_log(
        colmap_args + (scene_info.colmap_extra_args or []) + sparse_args,
        workspace_path / "reconstruction.log",
        cwd=workspace_path,
    )


def panorama_reconstruction(
    args: argparse.Namespace,
    scene_info: SceneInfo,
    num_threads: int,
    gpu_index: str,
    phase_tracker: _PhaseTracker | None = None,
) -> None:
    """Run the reusable pycolmap panorama pipeline for a benchmark scene."""
    phase_tracker = phase_tracker or _PhaseTracker()
    workspace_path = scene_info.workspace_path
    sparse_path = workspace_path / scene_info.reconstruction_subdir

    if args.overwrite_reconstruction and workspace_path.exists():
        shutil.rmtree(workspace_path)
    if sparse_path.exists():
        pycolmap.logging.info("Skipping reconstruction, as it already exists")
        return
    if args.feature != "sift":
        raise ValueError("Panorama reconstruction currently supports SIFT only")
    if args.mapper == "hierarchical":
        raise ValueError(
            "Panorama reconstruction does not support hierarchical mapping"
        )
    if args.uncalibrated:
        raise ValueError(
            "Equirectangular panorama reconstruction has fixed calibration"
        )
    if args.single_view_calibration:
        raise ValueError(
            "Panorama reconstruction does not support learned calibration"
        )

    render_type = scene_info.reconstruction_backend.removeprefix("panorama-")
    if render_type not in {"perspective_overlapping", "spherical"}:
        raise ValueError(
            f"Unknown panorama reconstruction backend: "
            f"{scene_info.reconstruction_backend}"
        )

    covisibility_path = None
    min_shared_points = args.covisibility_min_shared_points
    if (
        args.filter_covisibility
        and scene_info.covisibility_path is not None
        and scene_info.covisibility_path.exists()
    ):
        covisibility_path = scene_info.covisibility_path
        min_shared_points = (
            scene_info.covisibility_min_shared_points
            if scene_info.covisibility_min_shared_points is not None
            else args.covisibility_min_shared_points
        )

    workspace_path.mkdir(parents=True, exist_ok=True)
    phase_tracker.set("reconstruction")
    panorama.reconstruct(
        scene_info.image_path,
        workspace_path,
        panorama.PanoramaReconstructionOptions(
            matcher=panorama.Matcher.SEQUENTIAL,
            mapper=panorama.Mapper(args.mapper),
            render_type=panorama.PanoRenderType(render_type),
            random_seed=args.random_seed,
            num_threads=num_threads,
            gpu_index=gpu_index,
            use_gpu=args.use_gpu,
            covisibility_path=covisibility_path,
            covisibility_min_shared_points=min_shared_points,
            show_progress=False,
        ),
    )
    sparse_path.mkdir(parents=True, exist_ok=True)


def colmap_alignment(
    args: argparse.Namespace,
    sparse_path: Path,
    sparse_gt_path: Path,
    sparse_aligned_path: Path,
    max_ref_model_error: float,
) -> None:
    if args.overwrite_alignment and sparse_aligned_path.exists():
        shutil.rmtree(sparse_aligned_path)
    if sparse_aligned_path.exists():
        pycolmap.logging.info("Skipping alignment, as it already exists")
        return

    if sparse_path.exists():
        sparse_aligned_path.mkdir(parents=True, exist_ok=True)
        _run_with_log(
            [
                args.colmap_path,
                "model_aligner",
                "--input_path",
                sparse_path,
                "--ref_model_path",
                sparse_gt_path,
                "--output_path",
                sparse_aligned_path,
                "--alignment_max_error",
                str(max_ref_model_error),
            ],
            sparse_aligned_path.parent / "alignment.log",
            check=False,
        )


def merge_sub_models(
    sub_models: list[pycolmap.Reconstruction],
) -> pycolmap.Reconstruction:
    """Merge estimated sub-models into a single reconstruction.

    Each sub-model keeps its own (independent) gauge, so sub-models are
    "randomly" aligned to each other. With this simple approach there is a
    small chance that images from different sub-models happen to be correctly
    aligned and the error is therefore underestimated, but this is very
    unlikely to happen.
    """
    sparse_merged = pycolmap.Reconstruction()
    for sparse in sub_models:
        for image in sparse.images.values():
            if image.image_id in sparse_merged.images:
                continue
            if image.camera_id not in sparse_merged.cameras:
                sparse_merged.add_camera(image.camera)
            if image.frame_id not in sparse_merged.frames:
                if image.frame.rig_id not in sparse_merged.rigs:
                    sparse_merged.add_rig(image.frame.rig)
                image.frame.reset_rig_ptr()
                sparse_merged.add_frame(image.frame)
            image.reset_camera_ptr()
            image.reset_frame_ptr()
            sparse_merged.add_image(image)
    return sparse_merged


def process_scene(
    args: argparse.Namespace,
    scene_info: SceneInfo,
    dataset: Dataset,
    num_threads: int,
    gpu_index: str = "-1",
    progress_status: Any = None,
) -> SceneResult:
    pycolmap.logging.info(
        f"Processing dataset={scene_info.dataset}, "
        f"category={scene_info.category}, "
        f"scene={scene_info.scene}"
    )

    position_accuracy_gt = dataset.position_accuracy_gt

    tracker = _PhaseTracker(progress_status, _scene_key(scene_info))

    tracker.set("setup")
    dataset.prepare_scene(scene_info)

    sparse_gt = pycolmap.Reconstruction(str(scene_info.sparse_gt_path))

    if scene_info.reconstruction_backend == "automatic":
        colmap_reconstruction(
            args=args,
            scene_info=scene_info,
            camera_priors_sparse_gt=(
                sparse_gt
                if not args.uncalibrated
                and not args.single_view_calibration
                and scene_info.has_camera_priors
                else None
            ),
            covisibility_sparse_gt=(
                sparse_gt
                if args.filter_covisibility
                and dataset.supports_covisibility_filtering
                else None
            ),
            num_threads=num_threads,
            gpu_index=gpu_index,
            phase_tracker=tracker,
        )
    else:
        panorama_reconstruction(
            args=args,
            scene_info=scene_info,
            num_threads=num_threads,
            gpu_index=gpu_index,
            phase_tracker=tracker,
        )

    tracker.set("evaluation")

    # Load all estimated sub-models. Both metrics keep the sub-models separate:
    # the relative set-based metric forms edges within a sub-model, and the
    # absolute metric scores each GT image against the best-aligned sub-model.
    # For absolute errors each sub-model is aligned to the GT independently.
    # These sub-models are turned into a flat error array via
    # compute_scene_errors.
    sub_models: list[pycolmap.Reconstruction] = []
    num_components = 0
    largest_component = 0
    reconstruction_path = (
        scene_info.workspace_path / scene_info.reconstruction_subdir
    )
    for sparse_path in reconstruction_path.iterdir():
        if not sparse_path.is_dir():
            continue
        num_components += 1
        sparse = None
        if args.error_type.startswith("relative"):
            sparse = pycolmap.Reconstruction(str(sparse_path))
        elif args.error_type.startswith("absolute"):
            sparse_aligned_path = (
                scene_info.workspace_path / "sparse_aligned" / sparse_path.name
            )
            colmap_alignment(
                args=args,
                sparse_path=sparse_path,
                sparse_gt_path=scene_info.sparse_gt_path,
                sparse_aligned_path=sparse_aligned_path,
                max_ref_model_error=position_accuracy_gt,
            )
            if (sparse_aligned_path / "images.bin").exists():
                sparse = pycolmap.Reconstruction(str(sparse_aligned_path))
        else:
            raise ValueError(f"Invalid error type: {args.error_type}")

        if sparse is None:
            continue

        largest_component = max(largest_component, sparse.num_images())
        sub_models.append(sparse)

    # Registered images counted as the union of names across all sub-models,
    # restricted to GT images so registered outliers (e.g. IMC2025) are not
    # counted and num_reg_images stays consistent with num_images.
    gt_image_names = {image.name for image in sparse_gt.images.values()}
    num_reg_images = len(
        {
            image.name
            for sub_model in sub_models
            for image in sub_model.images.values()
            if image.name in gt_image_names
        }
    )

    # Resolve per-image GT depths once so compute_scene_errors and
    # compute_direction_scored_ratio share the exact same parallax thresholds
    # without scanning sparse_gt twice.
    image_name_to_component = scene_info.image_name_to_component or {
        image.name: 0 for image in sparse_gt.images.values()
    }
    image_depths: dict[str, float] = {}
    min_parallax_deg = getattr(args, "min_parallax_deg", 0.5)
    if args.error_type.startswith("relative") and min_parallax_deg > 0.0:
        image_depths = _resolve_image_depths(
            scene_info=scene_info,
            sparse_gt=sparse_gt,
            image_name_to_component=image_name_to_component,
        )

    # The dataset turns the estimated sub-models into a flat error array. The
    # default implementation uses the set-based grouped metrics; datasets (e.g.
    # IMC2025) can customize the grouping or override the computation entirely.
    errors = compute_scene_errors(
        args=args,
        scene_info=scene_info,
        sub_models=sub_models,
        sparse_gt=sparse_gt,
        position_accuracy_gt=position_accuracy_gt,
        image_depths=image_depths,
    )

    direction_scored = float("nan")
    num_gt_pairs = 0
    if args.error_type.startswith("relative"):
        direction_scored, num_gt_pairs = compute_direction_scored_ratio(
            sparse_gt=sparse_gt,
            image_name_to_component=image_name_to_component,
            min_proj_center_dist=position_accuracy_gt,
            image_depths=image_depths,
            min_parallax_deg=min_parallax_deg,
        )

    tracker.set("finished")
    return SceneResult(
        scene_info=scene_info,
        errors=errors,
        num_images=sparse_gt.num_images(),
        num_reg_images=num_reg_images,
        num_components=num_components,
        largest_component=largest_component,
        direction_scored=direction_scored,
        num_gt_pairs=num_gt_pairs,
    )


def _parse_gpu_index(args: argparse.Namespace) -> list[int]:
    if args.gpu_index == "-1":
        if not pycolmap.has_cuda:
            return [-1]
        num_devices = pycolmap.get_num_cuda_devices()  # type: ignore[attr-defined]
        if num_devices <= 0:
            return [-1]
        return list(range(num_devices))
    indices = [int(idx) for idx in args.gpu_index.split(",") if idx.strip()]
    return indices if indices else [-1]


def _process_scene_with_gpu(
    scene_info_and_gpu: tuple[SceneInfo, str],
    args: argparse.Namespace,
    dataset: Dataset,
    num_threads: int,
    progress_status: Any = None,
) -> SceneResult:
    scene_info, gpu_index = scene_info_and_gpu
    return process_scene(
        args=args,
        scene_info=scene_info,
        dataset=dataset,
        num_threads=num_threads,
        gpu_index=gpu_index,
        progress_status=progress_status,
    )


@functools.cache
def _warn_nondeterministic(seed_flag: str, num_threads_per_scene: int) -> None:
    """Warns once per process; process_scenes() runs per dataset and seed."""
    pycolmap.logging.warning(
        f"{seed_flag} is set but "
        f"num_threads_per_scene={num_threads_per_scene} > 1: RANSAC seeds "
        "per thread, so results are NOT deterministic. Pass "
        "--threads_per_scene 1 for reproducible / paired A-B runs."
    )


def process_scenes(
    args: argparse.Namespace,
    scene_infos: list[SceneInfo],
    dataset: Dataset,
) -> MetricsByCatByScene:
    position_accuracy_gt = dataset.position_accuracy_gt
    rotation_accuracy_gt = dataset.rotation_accuracy_gt
    error_thresholds = get_error_thresholds(args)

    gpu_index = _parse_gpu_index(args)
    scene_gpu_pairs = [
        (scene_info, str(gpu_index[i % len(gpu_index)]))
        for i, scene_info in enumerate(scene_infos)
    ]

    num_parallel_scenes = min(args.num_parallel_scenes, len(scene_infos))
    if args.threads_per_scene > 0:
        num_threads_per_scene = args.threads_per_scene
    else:
        num_threads_per_scene = max(1, args.num_threads // num_parallel_scenes)
    if args.random_seed >= 0 and num_threads_per_scene != 1:
        _warn_nondeterministic(args.seed_flag, num_threads_per_scene)

    manager = None
    progress_status = None
    monitor_thread = None
    stop_event = threading.Event()
    if args.progress:
        manager = multiprocessing.Manager()
        progress_status = manager.dict()
        monitor_thread = threading.Thread(
            target=_run_progress_monitor,
            args=(progress_status, len(scene_infos), stop_event),
            daemon=True,
        )
        monitor_thread.start()

    try:
        p = multiprocessing.Pool(
            processes=num_parallel_scenes, initializer=_init_pool_worker
        )
        try:
            results = list(
                p.imap_unordered(
                    functools.partial(
                        _process_scene_with_gpu,
                        args=args,
                        dataset=dataset,
                        num_threads=num_threads_per_scene,
                        progress_status=progress_status,
                    ),
                    scene_gpu_pairs,
                    chunksize=1,
                )
            )
        except KeyboardInterrupt:
            pycolmap.logging.warning(
                "Interrupted, terminating workers and child processes..."
            )
            p.terminate()
            raise
        except BaseException:
            p.terminate()
            raise
        else:
            p.close()
        finally:
            p.join()
    finally:
        stop_event.set()
        if monitor_thread is not None:
            monitor_thread.join()
        if manager is not None:
            manager.shutdown()

    auc_min_error = (
        rotation_accuracy_gt
        if args.error_type.startswith("relative")
        else position_accuracy_gt
    )
    metrics: MetricsByCatByScene = collections.defaultdict(dict)
    for result in results:
        metrics[result.scene_info.category][result.scene_info.scene] = Metrics(
            aucs=compute_auc(
                result.errors,
                error_thresholds,
                min_error=auc_min_error,
            ),
            recalls=compute_recall(result.errors, error_thresholds),
            error_thresholds=error_thresholds,
            error_type=args.error_type,
            num_images=result.num_images,
            num_reg_images=result.num_reg_images,
            num_components=result.num_components,
            largest_component=result.largest_component,
            errors=np.asarray(result.errors),
            position_accuracy_gt=position_accuracy_gt,
            rotation_accuracy_gt=rotation_accuracy_gt,
            direction_scored=result.direction_scored,
            num_gt_pairs=result.num_gt_pairs,
        )

    for category in metrics:
        metrics[category].update(
            aggregate_scene_metrics(
                metrics[category].items(),
                error_thresholds=error_thresholds,
                error_type=args.error_type,
            )
        )

    return metrics


def aggregate_scene_metrics(
    scene_metrics: Iterable[tuple[str, Metrics]],
    error_thresholds: npt.NDArray[np.floating],
    error_type: str,
) -> dict[str, Metrics]:
    """Compute __avg__ (mean of per-scene metrics) and __all__ (recomputed
    from the pool of raw errors) summary entries from per-scene Metrics.

    Skips entries whose key starts and ends with "__" so this can be applied
    iteratively at higher levels (category -> dataset -> overall) without
    double-counting previously-emitted summaries.
    """
    real = [
        m
        for k, m in scene_metrics
        if not (k.startswith("__") and k.endswith("__"))
    ]
    if not real:
        return {}

    n = len(real)
    sum_num_images = sum(m.num_images for m in real)
    sum_num_reg_images = sum(m.num_reg_images for m in real)
    sum_num_components = sum(m.num_components for m in real)
    sum_largest_component = sum(m.largest_component for m in real)
    max_pos_acc = max(m.position_accuracy_gt for m in real)
    max_rot_acc = max(m.rotation_accuracy_gt for m in real)
    is_relative = error_type.startswith("relative")
    pooled_errors = np.concatenate([m.errors for m in real])

    finite_dirs = [
        m.direction_scored for m in real if math.isfinite(m.direction_scored)
    ]
    avg_dir = float(np.mean(finite_dirs)) if finite_dirs else float("nan")
    total_gt_pairs = sum(
        m.num_gt_pairs
        for m in real
        if math.isfinite(m.direction_scored) and m.num_gt_pairs > 0
    )
    pooled_dir = (
        sum(
            m.direction_scored * m.num_gt_pairs
            for m in real
            if math.isfinite(m.direction_scored) and m.num_gt_pairs > 0
        )
        / total_gt_pairs
        if total_gt_pairs > 0
        else float("nan")
    )

    summary = {
        "__avg__": Metrics(
            aucs=np.mean([m.aucs for m in real], axis=0),
            recalls=np.mean([m.recalls for m in real], axis=0),
            error_thresholds=error_thresholds,
            error_type=error_type,
            num_images=int(round(sum_num_images / n)),
            num_reg_images=int(round(sum_num_reg_images / n)),
            num_components=int(round(sum_num_components / n)),
            largest_component=int(round(sum_largest_component / n)),
            position_accuracy_gt=max_pos_acc,
            rotation_accuracy_gt=max_rot_acc,
            direction_scored=avg_dir,
            num_gt_pairs=int(round(total_gt_pairs / n))
            if total_gt_pairs > 0
            else 0,
        ),
    }
    if pooled_errors.size:
        scene_floors = [
            m.rotation_accuracy_gt if is_relative else m.position_accuracy_gt
            for m in real
            if m.errors.size
        ]
        min_floor = min(scene_floors) if scene_floors else 0.0
        max_floor = max(scene_floors) if scene_floors else 0.0
        if min_floor == max_floor:
            pooled_aucs = compute_auc(
                pooled_errors, error_thresholds, min_error=max_floor
            )
        else:
            clamped = np.concatenate(
                [
                    np.where(
                        m.errors
                        <= (
                            m.rotation_accuracy_gt
                            if is_relative
                            else m.position_accuracy_gt
                        ),
                        0.0,
                        m.errors,
                    )
                    for m in real
                    if m.errors.size
                ]
            )
            pooled_aucs = compute_auc(clamped, error_thresholds, min_error=0.0)
            if max_floor > 0.0:
                pooled_aucs = np.where(
                    error_thresholds < max_floor, np.nan, pooled_aucs
                )
        summary["__all__"] = Metrics(
            aucs=pooled_aucs,
            recalls=compute_recall(pooled_errors, error_thresholds),
            error_thresholds=error_thresholds,
            error_type=error_type,
            num_images=sum_num_images,
            num_reg_images=sum_num_reg_images,
            num_components=sum_num_components,
            largest_component=sum_largest_component,
            errors=pooled_errors,
            position_accuracy_gt=max_pos_acc,
            rotation_accuracy_gt=max_rot_acc,
            direction_scored=pooled_dir,
            num_gt_pairs=total_gt_pairs,
        )
    return summary


def get_error_thresholds(args: argparse.Namespace) -> npt.NDArray[np.floating]:
    if args.error_type.startswith("relative"):
        return np.array(args.rel_error_thresholds)
    elif args.error_type.startswith("absolute"):
        return np.array(args.abs_error_thresholds)
    else:
        raise ValueError(f"Invalid error type: {args.error_type}")


def get_scores(error_type: str, metrics: Metrics) -> npt.NDArray[np.floating]:
    if error_type.endswith("auc"):
        return metrics.aucs
    elif error_type.endswith("recall"):
        return metrics.recalls
    else:
        raise ValueError(f"Invalid error type: {error_type}")


def compute_image_depths(
    sparse_gt: pycolmap.Reconstruction,
) -> dict[str, float]:
    """Compute per-image median positive depth from GT 3D point observations.

    Returns ``{image.name: median_depth}`` in GT pose units for every posed GT
    image with at least one positive-depth 3D observation, or an empty dict
    when sparse_gt has no triangulated 3D points.
    """
    if sparse_gt.num_points3D() == 0:
        return {}
    points3d = sparse_gt.points3D
    image_depths: dict[str, float] = {}
    for image in sparse_gt.images.values():
        if not image.has_pose:
            continue
        cam_from_world = image.cam_from_world()
        rot = cam_from_world.rotation.matrix()
        trans_z = float(cam_from_world.translation[2])
        rot_z = rot[2]
        xyzs = [
            points3d[p2d.point3D_id].xyz
            for p2d in image.points2D
            if p2d.has_point3D() and p2d.point3D_id in points3d
        ]
        if not xyzs:
            continue
        depths = np.asarray(xyzs, dtype=np.float64) @ rot_z + trans_z
        valid = depths[np.isfinite(depths) & (depths > 0.0)]
        if valid.size:
            image_depths[image.name] = float(np.median(valid))
    return image_depths


def _resolve_image_depths(
    scene_info: SceneInfo,
    sparse_gt: pycolmap.Reconstruction,
    image_name_to_component: Mapping[str, int],
) -> dict[str, float]:
    """Resolve per-image depths for every GT image, keeping components separate.

    Uses ``scene_info.image_depths`` when provided, else computes them from
    ``sparse_gt``. Missing images fall back to their GT component's median
    depth, and finally to ``scene_info.scene_depth`` if provided.
    """
    raw = (
        dict(scene_info.image_depths)
        if scene_info.image_depths
        else compute_image_depths(sparse_gt)
    )
    resolved: dict[str, float] = {
        name: float(d)
        for name, d in raw.items()
        if math.isfinite(d) and d > 0.0
    }

    component_values: dict[int, list[float]] = collections.defaultdict(list)
    for name, depth in resolved.items():
        comp = image_name_to_component.get(name, OUTLIER_COMPONENT_ID)
        if comp != OUTLIER_COMPONENT_ID:
            component_values[comp].append(depth)
    component_medians = {
        comp: float(np.median(vals)) for comp, vals in component_values.items()
    }

    fallback = (
        float(scene_info.scene_depth)
        if scene_info.scene_depth is not None
        and math.isfinite(scene_info.scene_depth)
        and scene_info.scene_depth > 0.0
        else None
    )

    for image in sparse_gt.images.values():
        if image.name in resolved:
            continue
        comp = image_name_to_component.get(image.name, OUTLIER_COMPONENT_ID)
        if comp in component_medians:
            resolved[image.name] = component_medians[comp]
        elif fallback is not None:
            resolved[image.name] = fallback
    return resolved


def _pair_min_baseline(
    src_name: str,
    tgt_name: str,
    min_proj_center_dist: float,
    image_depths: Mapping[str, float] | None,
    tan_parallax: float,
) -> float:
    """Per-pair GT baseline guard using min(d_src, d_tgt) * tan(parallax)."""
    min_baseline = max(0.0, float(min_proj_center_dist))
    if image_depths and tan_parallax > 0.0:
        d_src = image_depths.get(src_name)
        d_tgt = image_depths.get(tgt_name)
        if (
            d_src is not None
            and d_tgt is not None
            and math.isfinite(d_src)
            and math.isfinite(d_tgt)
        ):
            pair_depth = min(d_src, d_tgt)
            if pair_depth > 0.0:
                min_baseline = max(min_baseline, pair_depth * tan_parallax)
    return min_baseline


def compute_direction_scored_ratio(
    sparse_gt: pycolmap.Reconstruction,
    image_name_to_component: dict[str, int],
    min_proj_center_dist: float,
    *,
    image_depths: Mapping[str, float] | None = None,
    min_parallax_deg: float = 0.0,
) -> tuple[float, int]:
    """Fraction of ordered GT pairs whose translation direction is scored."""
    gt_centers = {
        image.name: image.projection_center()
        for image in sparse_gt.images.values()
        if image.has_pose
    }
    names_by_component: dict[int, list[str]] = collections.defaultdict(list)
    for name, component in image_name_to_component.items():
        if component == OUTLIER_COMPONENT_ID or name not in gt_centers:
            continue
        names_by_component[component].append(name)

    tan_parallax = (
        math.tan(math.radians(min_parallax_deg))
        if math.isfinite(min_parallax_deg) and 0.0 < min_parallax_deg < 90.0
        else 0.0
    )
    floor_dist = max(0.0, float(min_proj_center_dist))

    total_pairs = 0
    scored_pairs = 0
    for group_names in names_by_component.values():
        m = len(group_names)
        if m < 2:
            continue
        centers = np.asarray(
            [gt_centers[name] for name in group_names], dtype=np.float64
        )
        diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
        dist = np.linalg.norm(diff, axis=2)
        iu, ju = np.triu_indices(m, k=1)
        pair_dist = dist[iu, ju]
        total_pairs += 2 * len(pair_dist)

        thresholds = np.full(len(pair_dist), floor_dist, dtype=np.float64)
        if image_depths and tan_parallax > 0.0:
            d_vec = np.asarray(
                [image_depths.get(name, np.nan) for name in group_names],
                dtype=np.float64,
            )
            d_pair = np.minimum(d_vec[iu], d_vec[ju])
            valid = np.isfinite(d_pair) & (d_pair > 0.0)
            thresholds = np.where(
                valid, np.maximum(thresholds, d_pair * tan_parallax), thresholds
            )

        scored = (pair_dist > 0.0) & (pair_dist >= thresholds)
        scored_pairs += 2 * int(np.sum(scored))

    if total_pairs == 0:
        return float("nan"), 0
    return scored_pairs / total_pairs, total_pairs


def compute_rel_pose_error(
    tgt_from_src_est: pycolmap.Rigid3d,
    tgt_from_src_gt: pycolmap.Rigid3d,
    min_proj_center_dist: float,
) -> tuple[float, float]:
    """Angular relative pose errors (dt, dR) in degrees.

    dR is the geodesic rotation error and dt is the angular distance between
    the relative translation directions. If the GT baseline is shorter than
    min_proj_center_dist, the translation direction is unstable and dt is set
    to zero (when the estimated translation is finite), so only rotation error
    is measured.
    """
    estimated_from_gt = tgt_from_src_est.inverse() * tgt_from_src_gt

    gt_baseline = float(np.linalg.norm(tgt_from_src_gt.translation))
    if gt_baseline == 0.0 or gt_baseline < min_proj_center_dist:
        # If the cameras almost coincide (or fall below the parallax guard),
        # the angular direction distance is unstable, because a small position
        # change can cause a large directional error. In this case, we only
        # measure rotational error as long as the estimated translation is
        # finite.
        dt = (
            0.0
            if bool(np.all(np.isfinite(tgt_from_src_est.translation)))
            else 180.0
        )
    else:
        dt = vec_angular_dist_deg(
            tgt_from_src_est.translation, tgt_from_src_gt.translation
        )

    dR = np.rad2deg(estimated_from_gt.rotation.angle())
    return dt, dR


def compute_scene_errors(
    args: argparse.Namespace,
    scene_info: SceneInfo,
    sub_models: list[pycolmap.Reconstruction],
    sparse_gt: pycolmap.Reconstruction,
    position_accuracy_gt: float,
    image_depths: Mapping[str, float] | None = None,
) -> npt.NDArray[np.floating]:
    """Compute the flat error array for a reconstructed scene.

    Keeps the estimated sub-models separate and computes the set-based,
    GT-component-aware relative or absolute pose errors against the ground
    truth. The GT components come from scene_info.image_name_to_component,
    defaulting to a single reconstruction (all GT images in component 0) when
    the dataset does not provide one. Datasets can populate that mapping (via
    list_scenes) to control the grouping.
    """
    image_name_to_component = scene_info.image_name_to_component or {
        image.name: 0 for image in sparse_gt.images.values()
    }
    if args.error_type.startswith("relative"):
        min_parallax_deg = getattr(args, "min_parallax_deg", 0.5)
        resolved_depths: Mapping[str, float] | None = image_depths
        if resolved_depths is None and min_parallax_deg > 0.0:
            resolved_depths = _resolve_image_depths(
                scene_info=scene_info,
                sparse_gt=sparse_gt,
                image_name_to_component=image_name_to_component,
            )
        return compute_grouped_rel_errors(
            sparse_gt=sparse_gt,
            sub_models=sub_models,
            image_name_to_component=image_name_to_component,
            min_proj_center_dist=position_accuracy_gt,
            image_depths=resolved_depths,
            min_parallax_deg=min_parallax_deg,
        )
    elif args.error_type.startswith("absolute"):
        return compute_grouped_abs_errors(
            sparse_gt=sparse_gt,
            sub_models=sub_models,
            image_name_to_component=image_name_to_component,
        )
    else:
        raise ValueError(f"Invalid error type: {args.error_type}")


def compute_grouped_rel_errors(
    sparse_gt: pycolmap.Reconstruction,
    sub_models: list[pycolmap.Reconstruction],
    image_name_to_component: dict[str, int],
    min_proj_center_dist: float,
    *,
    image_depths: Mapping[str, float] | None = None,
    min_parallax_deg: float = 0.0,
) -> npt.NDArray[np.floating]:
    """Set-based relative pose errors over the graph of image pairs.

    Let A be the set of ordered image pairs (i, j) that share an estimated
    sub-model and B the set of ordered pairs that share a GT component (as
    defined by image_name_to_component). For pairs in A n B we measure the
    relative pose error; for pairs in the symmetric difference (grouped in only
    one of the two, i.e. wrong merges / registered outliers or failed /
    fragmented registrations) we assign the maximum error of 180 degrees. The
    returned error array covers all pairs in A u B.

    A and B are materialized as flat collections and scored in a single pass.
    A is a multiset (tgt_from_src_est_edges): an image may appear in several
    sub-models, so the same edge can carry several estimated relative poses,
    each contributing one error entry.
    """
    gt_cam_from_world = {
        image.name: image.cam_from_world()
        for image in sparse_gt.images.values()
    }

    # A: ordered estimated edges -> list of relative poses (one per sub-model
    # containing both endpoints). Keeping a list makes A a multiset.
    tgt_from_src_est_edges: dict[tuple[str, str], list[pycolmap.Rigid3d]] = (
        collections.defaultdict(list)
    )
    for sub_model in sub_models:
        cam_from_world = {
            image.name: image.cam_from_world()
            for image in sub_model.images.values()
        }
        for src_name, tgt_name in itertools.permutations(cam_from_world, 2):
            tgt_from_src_est = (
                cam_from_world[tgt_name] * cam_from_world[src_name].inverse()
            )
            tgt_from_src_est_edges[(src_name, tgt_name)].append(
                tgt_from_src_est
            )

    # B: ordered GT edges grouped by GT component. Outliers never belong to a
    # GT component, and names absent from sparse_gt cannot form a measurable GT
    # edge, so both are excluded here.
    names_by_component: dict[int, list[str]] = collections.defaultdict(list)
    for name, component in image_name_to_component.items():
        if component == OUTLIER_COMPONENT_ID or name not in gt_cam_from_world:
            continue
        names_by_component[component].append(name)
    gt_edges: set[tuple[str, str]] = set()
    for group_names in names_by_component.values():
        gt_edges.update(itertools.permutations(group_names, 2))

    tan_parallax = (
        math.tan(math.radians(min_parallax_deg))
        if math.isfinite(min_parallax_deg) and 0.0 < min_parallax_deg < 90.0
        else 0.0
    )

    errors: list[float] = []
    # Score edges in sorted order: set iteration order depends on the
    # per-process hash seed, so an unsorted union would permute the error
    # array from run to run.
    for edge in sorted(set(tgt_from_src_est_edges) | gt_edges):
        src_name, tgt_name = edge
        tgt_from_src_ests = tgt_from_src_est_edges.get(edge, [])
        if edge in gt_edges:
            tgt_from_src_gt = (
                gt_cam_from_world[tgt_name]
                * gt_cam_from_world[src_name].inverse()
            )
            pair_min_dist = _pair_min_baseline(
                src_name,
                tgt_name,
                min_proj_center_dist,
                image_depths,
                tan_parallax,
            )
            if not tgt_from_src_ests:
                # Edge in B - A: failed / fragmented registration.
                errors.append(180.0)
            for tgt_from_src_est in tgt_from_src_ests:
                # Edge in A n B: measure the relative pose error.
                dt, dR = compute_rel_pose_error(
                    tgt_from_src_est, tgt_from_src_gt, pair_min_dist
                )
                errors.append(max(dt, dR))
        else:
            # Edge in A - B: wrong merge or registered outlier.
            errors.extend(180.0 for _ in tgt_from_src_ests)

    if not errors:
        # No evaluable pairs (e.g. only singleton GT reconstructions). Report
        # the worst case rather than raising downstream on an empty array.
        return np.array([180.0])
    return np.array(errors)


def compute_abs_errors(
    sparse_gt: pycolmap.Reconstruction,
    sparse: pycolmap.Reconstruction,
    image_name_to_component: dict[str, int] | None = None,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Computes rotational and translational absolute pose errors.

    Assumes that the input reconstructions are aligned in the same coordinate
    system. Iterates over the estimated reconstruction (sparse) and computes one
    error per sparse image that also exists in the ground truth, in
    sparse.images.values() order; sparse images absent from the GT are skipped.

    When image_name_to_component is given, the reconstruction is treated as
    covering a single GT component: the component with the smallest mean finite
    translational error is kept intact and every other image (other components,
    outliers, or images missing from the mapping) is set to the maximum error
    (inf translation, 180 rotation). Without the mapping the raw per-image
    errors are returned.
    """

    if sparse is None:
        pycolmap.logging.error("Reconstruction or alignment failed")
        return (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
        )

    gt_images = {image.name: image for image in sparse_gt.images.values()}

    names: list[str] = []
    dt_list: list[float] = []
    dR_list: list[float] = []
    for image in sparse.images.values():
        image_gt = gt_images.get(image.name)
        if image_gt is None:
            continue

        estimated_from_gt = (
            image.cam_from_world() * image_gt.cam_from_world().inverse()
        )

        names.append(image.name)
        dt_list.append(float(np.linalg.norm(estimated_from_gt.translation)))
        dR_list.append(float(np.rad2deg(estimated_from_gt.rotation.angle())))

    dts = np.array(dt_list, dtype=np.float64)
    dRs = np.array(dR_list, dtype=np.float64)

    if image_name_to_component is None:
        return dts, dRs

    best_component = _best_component(names, dts, image_name_to_component)

    # Keep only the best component intact; max out every other image (other
    # components, outliers, or names missing from the mapping). When no
    # component is selectable (best_component is None) every image is maxed out.
    for i, name in enumerate(names):
        in_best_component = (
            best_component is not None
            and image_name_to_component.get(name) == best_component
        )
        if not in_best_component:
            dts[i] = np.inf
            dRs[i] = 180

    return dts, dRs


def _best_component(
    names: list[str],
    dts: npt.NDArray[np.floating],
    image_name_to_component: dict[str, int],
) -> int | None:
    """GT component id with the smallest mean finite translational error.

    Returns None when no image maps to a selectable component. Outliers and
    names missing from the mapping never form a selectable component.
    """
    finite_dts_by_component: dict[int, list[float]] = collections.defaultdict(
        list
    )
    for name, dt in zip(names, dts, strict=True):
        component = image_name_to_component.get(name)
        if (
            component is not None
            and component != OUTLIER_COMPONENT_ID
            and np.isfinite(dt)
        ):
            finite_dts_by_component[component].append(float(dt))
    if not finite_dts_by_component:
        return None
    return min(
        finite_dts_by_component,
        key=lambda component: float(
            np.mean(finite_dts_by_component[component])
        ),
    )


def compute_grouped_abs_errors(
    sparse_gt: pycolmap.Reconstruction,
    sub_models: list[pycolmap.Reconstruction],
    image_name_to_component: dict[str, int],
) -> npt.NDArray[np.floating]:
    """GT-component-aware absolute pose errors.

    Each estimated sub-model is assumed to be aligned to the GT. A GT image
    that is registered in n sub-models contributes n (translational) errors,
    one per reconstruction; a GT image registered in no sub-model contributes a
    single infinite error (a failure). Within each sub-model only its
    best-matching GT component (smallest mean finite error) is kept intact and
    every other GT image is maxed out (see compute_abs_errors). Because the
    selection is per sub-model, a scene with several GT components can credit
    several of them, one per sub-model. With a single component this reduces to
    the standard absolute metric.
    """
    gt_names = [image.name for image in sparse_gt.images.values()]
    gt_name_set = set(gt_names)

    # Flat node multiset keyed by GT image name: one translational error per
    # (GT image, sub-model) registration. compute_abs_errors keeps each
    # sub-model's best GT component intact and maxes out (inf) every other
    # registered image, which still contributes an error. Its returned errors
    # are aligned to the sub-model's images that also exist in the GT, in
    # sub_model.images.values() order, so we rebuild the names with the same
    # filter/order.
    errors_by_name: dict[str, list[float]] = collections.defaultdict(list)
    for sub_model in sub_models:
        sub_dts, _ = compute_abs_errors(
            sparse_gt=sparse_gt,
            sparse=sub_model,
            image_name_to_component=image_name_to_component,
        )
        sub_names = [
            image.name
            for image in sub_model.images.values()
            if image.name in gt_name_set
        ]
        for name, dt in zip(sub_names, sub_dts, strict=True):
            errors_by_name[name].append(float(dt))

    # A GT image registered in no sub-model counts as a single failure.
    for name in gt_names:
        if not errors_by_name[name]:
            errors_by_name[name].append(np.inf)

    # Flatten the node dict in GT image order.
    return np.array([dt for name in gt_names for dt in errors_by_name[name]])


def compute_auc(
    errors: npt.NDArray[np.floating],
    thresholds: npt.NDArray[np.floating],
    min_error: float = 0,
) -> npt.NDArray[np.floating]:
    num_elems = len(errors)
    if len(errors) == 0:
        raise ValueError("No errors to evaluate")

    errors = np.sort(errors)
    recalls = (np.arange(num_elems) + 1) / num_elems

    if min_error > 0:
        min_index = np.searchsorted(errors, min_error, side="right")
        min_recall = min_index / num_elems
        recalls = np.r_[min_recall, min_recall, recalls[min_index:]]
        errors = np.r_[0, min_error, errors[min_index:]]
    else:
        recalls = np.r_[0, recalls]
        errors = np.r_[0, errors]

    aucs: npt.NDArray[np.float64] = np.zeros(len(thresholds), dtype=np.float64)
    for i, t in enumerate(thresholds):
        if min_error > 0 and t < min_error:
            aucs[i] = np.nan
            continue
        last_index = np.searchsorted(errors, t, side="right")
        r = np.r_[recalls[:last_index], recalls[last_index - 1]]
        e = np.r_[errors[:last_index], t]
        auc = np.trapezoid(r, x=e) / t
        aucs[i] = auc * 100

    return aucs


def compute_recall(
    errors: npt.NDArray[np.floating],
    thresholds: npt.NDArray[np.floating],
    min_error: float = 0,
) -> npt.NDArray[np.floating]:
    num_elems = len(errors)
    if num_elems == 0:
        raise ValueError("No errors to evaluate")

    recalls: npt.NDArray[np.float64] = np.zeros(
        len(thresholds), dtype=np.float64
    )
    for i, t in enumerate(thresholds):
        recalls[i] = 100 * np.sum(errors <= t) / num_elems

    return recalls


def compute_avg_metrics(
    scene_metrics: MetricsByScene,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    auc_sum = None
    recall_sum = None
    num_scenes = 0
    for scene, metrics in scene_metrics.items():
        if scene.startswith("__") and scene.endswith("__"):
            continue
        num_scenes += 1
        if auc_sum is None:
            auc_sum = copy.copy(metrics.aucs)
        if recall_sum is None:
            recall_sum = copy.copy(metrics.recalls)
        else:
            for i in range(len(auc_sum)):
                auc_sum[i] += metrics.aucs[i]
            for i in range(len(recall_sum)):
                recall_sum[i] += metrics.recalls[i]
    return np.array(auc_sum) / num_scenes, np.array(recall_sum) / num_scenes


def diff_metrics(
    metrics_a: MetricsByDatasetByCatByScene,
    metrics_b: MetricsByDatasetByCatByScene,
) -> MetricsByDatasetByCatByScene:
    """Computes difference between two sets of metrics.

    Raises exception if the metrics are inconsistent.
    """
    metrics_diff = copy.deepcopy(metrics_a)
    for dataset, category_metrics_a in metrics_a.items():
        if dataset not in metrics_b:
            raise ValueError(f"Dataset {dataset} not found in metrics_b")
        category_metrics_b = metrics_b[dataset]
        for category, scene_metrics_a in category_metrics_a.items():
            if category not in category_metrics_b:
                raise ValueError(f"Category {category} not found in metrics_b")
            scene_metrics_b = category_metrics_b[category]
            for scene, metrics_a_item in scene_metrics_a.items():
                if scene not in scene_metrics_b:
                    raise ValueError(f"Scene {scene} not found in metrics_b")
                metrics_b_item = scene_metrics_b[scene]
                if (
                    metrics_a_item.error_type != metrics_b_item.error_type
                    or not np.all(
                        metrics_a_item.error_thresholds
                        == metrics_b_item.error_thresholds
                    )
                ):
                    raise ValueError("Inconsistent error thresholds or types")
                metrics_diff[dataset][category][scene] = Metrics(
                    aucs=metrics_a_item.aucs - metrics_b_item.aucs,
                    recalls=metrics_a_item.recalls - metrics_b_item.recalls,
                    error_thresholds=metrics_a_item.error_thresholds,
                    error_type=metrics_a_item.error_type,
                    num_images=metrics_a_item.num_images
                    - metrics_b_item.num_images,
                    num_reg_images=metrics_a_item.num_reg_images
                    - metrics_b_item.num_reg_images,
                    num_components=metrics_a_item.num_components
                    - metrics_b_item.num_components,
                    largest_component=metrics_a_item.largest_component
                    - metrics_b_item.largest_component,
                    position_accuracy_gt=max(
                        metrics_a_item.position_accuracy_gt,
                        metrics_b_item.position_accuracy_gt,
                    ),
                    rotation_accuracy_gt=max(
                        metrics_a_item.rotation_accuracy_gt,
                        metrics_b_item.rotation_accuracy_gt,
                    ),
                )
    return metrics_diff


# Thresholds at or below this multiple of GT accuracy are flagged as
# noise-floor-limited in printed result tables.
NOISE_FLOOR_MULTIPLIER = 2.0


def is_threshold_noise_limited(threshold: float, metrics: Metrics) -> bool:
    """Whether threshold lies within 2x the GT accuracy floor."""
    accuracy = (
        metrics.rotation_accuracy_gt
        if metrics.error_type.startswith("relative")
        else metrics.position_accuracy_gt
    )
    return accuracy > 0.0 and threshold <= NOISE_FLOOR_MULTIPLIER * accuracy


def _is_summary_scene(scene: str) -> bool:
    """Whether a scene name is an aggregate row (e.g. __avg__, __all__)."""
    return scene.startswith("__") and scene.endswith("__")


def create_result_table(
    dataset_metrics: MetricsByDatasetByCatByScene,
) -> str:
    first_metrics = next(
        iter(next(iter(next(iter(dataset_metrics.values())).values())).values())
    )

    is_auc = first_metrics.error_type.endswith("auc")
    is_relative = first_metrics.error_type.startswith("relative")
    score_type = "AUC" if is_auc else "Recall"
    score_unit = "deg" if is_relative else "cm"
    label = f"{score_type} @ X {score_unit} (%)"
    raw_thresholds = first_metrics.error_thresholds
    thresholds = raw_thresholds if is_relative else 100 * raw_thresholds  # cm

    column = "scenes"
    size_scenes = max(
        len(column) + 2,
        max(
            len(s)
            for d in dataset_metrics.values()
            for c in d.values()
            for s in c
        ),
    )
    show_dir = is_relative and any(
        math.isfinite(m.direction_scored)
        for d in dataset_metrics.values()
        for c in d.values()
        for m in c.values()
    )
    any_noise_limited = any(
        is_threshold_noise_limited(float(t), m)
        for d in dataset_metrics.values()
        for c in d.values()
        for m in c.values()
        for t in raw_thresholds
    )
    col_width = 7 if any_noise_limited else 6
    size_aucs = max(len(label) + 2, len(thresholds) * (col_width + 1) - 1)
    size_imgs = 12
    size_comps = 12
    size_dir = 6
    size_sep = (
        size_scenes
        + size_aucs
        + size_imgs
        + size_comps
        + 3
        + (size_dir + 1 if show_dir else 0)
    )
    header = (
        f"{column:=^{size_scenes}} {label:=^{size_aucs}} "
        f"{'images':=^{size_imgs}} {'components':=^{size_comps}}"
        + (f" {'dir%':=^{size_dir}}" if show_dir else "")
    )
    header += "\n" + " " * (size_scenes + 1)
    header += " ".join(f"{str(t).rstrip('.'):^{col_width}}" for t in thresholds)
    header += "    reg   all  num largest" + (
        f" {'scored':>{size_dir}}" if show_dir else ""
    )
    text = [header]

    def render_block(
        header_text: str,
        scene_metrics: MetricsByScene,
        header_fill: str = "=",
    ) -> None:
        text.append(f"\n{header_text:{header_fill}^{size_sep}}")
        any_scene_row = False
        summary_separator_drawn = False
        for scene, metrics in sorted(
            scene_metrics.items(),
            key=lambda x: (
                x[0].startswith("__"),
                x[0],
            ),
        ):
            scores = get_scores(first_metrics.error_type, metrics)
            assert len(scores) == len(thresholds)
            row = ""
            is_summary = _is_summary_scene(scene)
            if is_summary and any_scene_row and not summary_separator_drawn:
                row += "-" * size_sep + "\n"
                summary_separator_drawn = True
            if not is_summary:
                any_scene_row = True
            if scene == "__avg__":
                scene = "average"
            if scene == "__all__":
                scene = "overall"
            row += f"{scene:<{size_scenes}} "
            cells = []
            for score, t in zip(scores, raw_thresholds, strict=True):
                if not math.isfinite(score):
                    cells.append(f"{'n/a':>{col_width}}")
                elif any_noise_limited:
                    suffix = (
                        "*"
                        if is_threshold_noise_limited(float(t), metrics)
                        else " "
                    )
                    cells.append(f"{score:>6.2f}{suffix}")
                else:
                    cells.append(f"{score:>6.2f}")
            row += " ".join(cells)
            row += f" {metrics.num_reg_images:6d}"
            row += f"{metrics.num_images:6d}"
            row += f" {metrics.num_components:4d}"
            row += f"{metrics.largest_component:8d}"
            if show_dir:
                if math.isfinite(metrics.direction_scored):
                    row += f" {100.0 * metrics.direction_scored:6.1f}"
                else:
                    row += f" {'n/a':>{size_dir}}"
            text.append(row)

    overall_scene_metrics: list[tuple[str, Metrics]] = []
    for dataset, category_metrics in dataset_metrics.items():
        dataset_scene_metrics: list[tuple[str, Metrics]] = []
        for category, scene_metrics in category_metrics.items():
            render_block(f"{dataset}={category}", scene_metrics)
            dataset_scene_metrics.extend(scene_metrics.items())
        if len(category_metrics) > 1:
            render_block(
                dataset,
                aggregate_scene_metrics(
                    dataset_scene_metrics,
                    error_thresholds=first_metrics.error_thresholds,
                    error_type=first_metrics.error_type,
                ),
                header_fill="#",
            )
        overall_scene_metrics.extend(dataset_scene_metrics)

    if len(dataset_metrics) > 1:
        render_block(
            "overall",
            aggregate_scene_metrics(
                overall_scene_metrics,
                error_thresholds=first_metrics.error_thresholds,
                error_type=first_metrics.error_type,
            ),
            header_fill="#",
        )

    if any_noise_limited:
        text.append(
            "\n* threshold <= 2x GT accuracy floor (noise-floor-limited)"
        )

    return "\n".join(text)


def load_report(path: Path) -> MetricsByDatasetByCatByScene:
    """Loads a report pickled by evaluate.py."""
    with open(path, "rb") as report_file:
        return pickle.load(report_file)


def _collect_reports(prefix: Path) -> dict[int, Path] | Path:
    """Collects the reports of one variant given as a report path prefix.

    Returns seed -> path for the <prefix>_s<seed>.pkl reports of a seeded run,
    or the single <prefix>.pkl path of an unseeded one.
    """
    reports: dict[int, Path] = {}
    for path in prefix.parent.glob(f"{prefix.name}_s*.pkl"):
        seed = path.stem[len(prefix.name) + 2 :]
        if seed.isdigit():
            reports[int(seed)] = path
    if reports:
        return reports
    path = prefix.with_name(f"{prefix.name}.pkl")
    if not path.exists():
        raise SystemExit(
            f"found neither {prefix.name}_s<seed>.pkl reports nor {path}"
        )
    return path


def collect_reports(
    path: Path | None, prefix: Path | None
) -> dict[int, Path] | Path:
    """Collects one variant's reports from a report path or a path prefix.

    Returns the single report path, or seed -> path for the
    <prefix>_s<seed>.pkl reports of a seeded run.
    """
    if path is not None:
        if not path.exists():
            raise SystemExit(f"no such report: {path}")
        return path
    assert prefix is not None
    return _collect_reports(prefix)


def pair_reports(
    reports_a: dict[int, Path] | Path,
    reports_b: dict[int, Path] | Path,
    labels: Sequence[str] = ("A", "B"),
    seeds: list[int] | None = None,
) -> tuple[list[Path], list[Path], list[int] | None]:
    """Pairs up the collected reports of two variants.

    Seeded variants are matched on the seeds they have in common; pass seeds
    to restrict the comparison to a subset. A variant that is a single report
    is compared against every seed of the other.
    """
    label_a, label_b = labels

    if isinstance(reports_a, dict) and isinstance(reports_b, dict):
        # Both seeded: pair them up on the seeds they have in common.
        shared = sorted(set(reports_a) & set(reports_b))
        if not shared:
            raise SystemExit(
                f"{label_a} and {label_b} share no seed, but the "
                "comparison is paired per seed "
                f"({label_a}: {sorted(reports_a)}, "
                f"{label_b}: {sorted(reports_b)})"
            )
        for label, reports in ((label_a, reports_a), (label_b, reports_b)):
            dropped = sorted(set(reports) - set(shared))
            if dropped:
                pycolmap.logging.warning(
                    f"ignoring {len(dropped)} of {label}'s "
                    f"{len(reports)} reports, seed(s) {dropped}: the other "
                    "variant has no report for them"
                )
    elif isinstance(reports_a, dict):
        # Only A seeded: B is a single run, compared against each of A's seeds.
        shared = sorted(reports_a)
    elif isinstance(reports_b, dict):
        shared = sorted(reports_b)
    else:
        # Neither seeded: a plain one-to-one comparison.
        return [reports_a], [reports_b], None

    if seeds is not None:
        unknown = sorted(set(seeds) - set(shared))
        if unknown:
            pycolmap.logging.warning(
                f"skipping seed(s) {unknown}: not present for both variants"
            )
        shared = [seed for seed in shared if seed in set(seeds)]
        if not shared:
            raise SystemExit(f"none of the seeds {seeds} is available")

    def paths(reports: dict[int, Path] | Path) -> list[Path]:
        if isinstance(reports, Path):
            return [reports] * len(shared)
        return [reports[seed] for seed in shared]

    return paths(reports_a), paths(reports_b), shared


def _first_metrics(report: MetricsByDatasetByCatByScene) -> Metrics:
    return next(iter(next(iter(next(iter(report.values())).values())).values()))


def _common_scene_keys(
    reports: list[MetricsByDatasetByCatByScene],
) -> list[SceneKey]:
    """Scene keys present in every report, ordered as in the first report."""
    key_sets: list[set[SceneKey]] = []
    for report in reports:
        keys: set[SceneKey] = set()
        for dataset, cat_metrics in report.items():
            for category, scene_metrics in cat_metrics.items():
                for scene in scene_metrics:
                    keys.add((dataset, category, scene))
        key_sets.append(keys)
    shared: set[SceneKey] = set()
    if key_sets:
        shared = key_sets[0].intersection(*key_sets[1:])
    ordered: list[SceneKey] = []
    for dataset, cat_metrics in reports[0].items():
        for category, scene_metrics in cat_metrics.items():
            for scene in scene_metrics:
                if (dataset, category, scene) in shared:
                    ordered.append((dataset, category, scene))
    return ordered


def _stack_scores(
    reports: list[MetricsByDatasetByCatByScene],
    key: SceneKey,
    error_type: str,
) -> npt.NDArray[np.floating]:
    """Scores for one scene across reports, shaped (num_reports, num_thr)."""
    dataset, category, scene = key
    return np.array(
        [
            get_scores(error_type, report[dataset][category][scene])
            for report in reports
        ]
    )


def _render_meanstd(
    title: str,
    per_key_stack: dict[SceneKey, npt.NDArray[np.floating]],
    keys: list[SceneKey],
    error_type: str,
    thresholds: npt.NDArray[np.floating],
    num_runs: int,
    signed: bool = False,
    num_reported: int | None = None,
) -> str:
    """Renders one mean +/- std table over runs, per scene x threshold.

    per_key_stack maps each key to a (num_runs, num_thresholds) score array.
    num_reported is shown in the trailing N column as the number of distinct
    runs behind the statistics, which is 1 for a single run compared against
    every seed of the other variant, and whose std is then zero.
    """
    is_relative = error_type.startswith("relative")
    thresholds_disp = thresholds if is_relative else 100 * thresholds
    size_scene = max(8, max(len(s) for _, _, s in keys))
    size_cell = 12  # "+dd.dd±dd.dd"
    fmt = "{:+6.2f}±{:5.2f}" if signed else "{:6.2f}±{:5.2f}"
    header = f"{'scene':<{size_scene}} {'N':>3} " + " ".join(
        f"{'@' + str(t).rstrip('.'):^{size_cell}}" for t in thresholds_disp
    )
    num_reported = num_runs if num_reported is None else num_reported
    lines: list[str] = [title, header, "-" * len(header)]
    prev_summary = False
    for key in sorted(keys, key=lambda k: (_is_summary_scene(k[2]), k)):
        scene = key[2]
        if _is_summary_scene(scene) and not prev_summary:
            lines.append("-" * len(header))
            prev_summary = True
        scores = per_key_stack[key]  # (num_runs, num_thresholds)
        mean = scores.mean(axis=0)
        std = (
            scores.std(axis=0, ddof=1) if num_runs > 1 else np.zeros_like(mean)
        )
        label = {"__avg__": "average", "__all__": "overall"}.get(scene, scene)
        cells = " ".join(
            fmt.format(m, s) for m, s in zip(mean, std, strict=True)
        )
        lines.append(f"{label:<{size_scene}} {num_reported:>3} {cells}")
    return "\n".join(lines)


def compare_reports(
    report_a_paths: list[Path],
    report_b_paths: list[Path],
    labels: Sequence[str] = ("A", "B"),
    seeds: list[int] | None = None,
) -> None:
    """Logs an A vs B comparison of two sets of paired reports.

    With one report per variant this prints the usual result tables for A, B
    and A - B. With several reports per variant (one per seed, paired by
    position) it instead prints mean +/- std over the runs, with A - B computed
    per seed before averaging.
    """
    if len(report_a_paths) != len(report_b_paths):
        raise SystemExit(
            "A and B must have the same number of reports (paired by seed): "
            f"{len(report_a_paths)} vs {len(report_b_paths)}"
        )
    num_runs = len(report_a_paths)
    if num_runs == 0:
        raise SystemExit("no reports to compare")
    if seeds is not None and len(seeds) != num_runs:
        raise SystemExit(
            f"seed count ({len(seeds)}) != report count ({num_runs})"
        )
    label_a, label_b = labels

    reports_a = [load_report(path) for path in report_a_paths]
    reports_b = [load_report(path) for path in report_b_paths]

    if num_runs == 1:
        metrics_a, metrics_b = reports_a[0], reports_b[0]
        metrics_diff = diff_metrics(metrics_a, metrics_b)
        pycolmap.logging.info(
            f"Results {label_a}:\n" + create_result_table(metrics_a)
        )
        pycolmap.logging.info(
            f"Results {label_b}:\n" + create_result_table(metrics_b)
        )
        pycolmap.logging.info(
            f"Results {label_a} - {label_b}:\n"
            + create_result_table(metrics_diff)
        )
        return

    keys = _common_scene_keys(reports_a + reports_b)
    if not keys:
        raise SystemExit("No scenes shared across all reports.")

    for dataset, category, scene in keys:
        reference = reports_a[0][dataset][category][scene]
        for report in reports_a[1:] + reports_b:
            metrics = report[dataset][category][scene]
            if metrics.error_type != reference.error_type or not np.array_equal(
                metrics.error_thresholds, reference.error_thresholds
            ):
                raise ValueError(
                    "Inconsistent error thresholds or types for "
                    f"{dataset}/{category}/{scene}"
                )

    first_metrics = _first_metrics(reports_a[0])
    error_type = first_metrics.error_type
    thresholds = np.asarray(first_metrics.error_thresholds)
    score = "AUC" if error_type.endswith("auc") else "Recall"

    # A variant may be a single run compared against every seed of the other,
    # in which case it has no spread of its own and is labelled as such.
    single_a = len(set(report_a_paths)) == 1 and num_runs > 1
    single_b = len(set(report_b_paths)) == 1 and num_runs > 1
    # Both variants ran on the same seeds, so the difference is paired; a
    # single run broadcast against the other's seeds is not.
    shared = not (single_a or single_b)
    over_seeds = f"{score} mean ± std over {num_runs} seeds"

    seeds_label = " ".join(map(str, seeds)) if seeds is not None else "-"
    num_scenes = len([k for k in keys if not _is_summary_scene(k[2])])
    num_reconstructions = num_runs * (2 - single_a - single_b)
    pycolmap.logging.info(
        f"{label_a} vs {label_b}: {num_runs} seeds; "
        f"{num_reconstructions} reconstruction runs over {num_scenes} scenes; "
        f"seeds: [{seeds_label}]"
    )
    if single_a or single_b:
        single, seeded = (label_a, label_b) if single_a else (label_b, label_a)
        pycolmap.logging.warning(
            f"{single} is a single run compared against every seed of "
            f"{seeded}: the difference therefore carries only {seeded}'s "
            f"spread, and is not a paired (common random number) comparison. "
            f"Run {single} on the same seeds for that."
        )

    stacks_a = {k: _stack_scores(reports_a, k, error_type) for k in keys}
    stacks_b = {k: _stack_scores(reports_b, k, error_type) for k in keys}
    stacks_diff = {k: stacks_a[k] - stacks_b[k] for k in keys}

    common = (keys, error_type, thresholds, num_runs)
    pycolmap.logging.info(
        "\n"
        + _render_meanstd(
            f"A = {label_a}  "
            + (f"({score}, single run)" if single_a else f"({over_seeds})"),
            stacks_a,
            *common,
            num_reported=1 if single_a else num_runs,
        )
    )
    pycolmap.logging.info(
        "\n"
        + _render_meanstd(
            f"B = {label_b}  "
            + (f"({score}, single run)" if single_b else f"({over_seeds})"),
            stacks_b,
            *common,
            num_reported=1 if single_b else num_runs,
        )
    )
    pycolmap.logging.info(
        "\n"
        + _render_meanstd(
            f"A - B = {label_a} - {label_b}  ({over_seeds}, "
            + (
                "shared seeds -> paired)"
                if shared
                else f"seeds NOT shared -> {label_b if single_a else label_a}"
                "'s spread only)"
            ),
            stacks_diff,
            *common,
            signed=True,
        )
    )
