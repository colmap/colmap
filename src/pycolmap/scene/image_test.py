# SPDX-License-Identifier: BSD-3-Clause

import copy
import gc
import weakref
from collections.abc import Callable

import numpy as np
import pytest

import pycolmap


def test_image_default_init() -> None:
    image = pycolmap.Image()
    assert image is not None


def test_image_image_id_readwrite() -> None:
    image = pycolmap.Image()
    image.image_id = 10
    assert image.image_id == 10


def test_image_camera_id_readwrite() -> None:
    image = pycolmap.Image()
    image.camera_id = 5
    assert image.camera_id == 5


def test_image_frame_id_readwrite() -> None:
    image = pycolmap.Image()
    image.frame_id = 3
    assert image.frame_id == 3


def test_image_name_readwrite() -> None:
    image = pycolmap.Image()
    image.name = "test_image.jpg"
    assert image.name == "test_image.jpg"


def test_image_points2d_readwrite() -> None:
    image = pycolmap.Image()
    point_list = pycolmap.Point2DList()
    point_list.append(pycolmap.Point2D(xy=np.array([1.0, 2.0])))
    point_list.append(pycolmap.Point2D(xy=np.array([3.0, 4.0])))
    image.points2D = point_list
    assert len(image.points2D) == 2


def test_image_data_id_readonly() -> None:
    image = pycolmap.Image()
    data_id = image.data_id
    assert data_id is not None


def test_image_has_camera_id() -> None:
    image = pycolmap.Image()
    assert not image.has_camera_id()
    image.camera_id = 1
    assert image.has_camera_id()


def test_image_has_frame_id() -> None:
    image = pycolmap.Image()
    assert not image.has_frame_id()
    image.frame_id = 1
    assert image.has_frame_id()


def test_image_num_points2d() -> None:
    image = pycolmap.Image()
    assert image.num_points2D() == 0
    point_list = pycolmap.Point2DList()
    point_list.append(pycolmap.Point2D(xy=np.array([1.0, 2.0])))
    image.points2D = point_list
    assert image.num_points2D() == 1


def test_image_num_points3d_readonly() -> None:
    image = pycolmap.Image()
    assert image.num_points3D == 0


def test_image_has_pose_readonly() -> None:
    image = pycolmap.Image()
    assert isinstance(image.has_pose, bool)


def test_image_map_empty() -> None:
    image_map = pycolmap.ImageMap()
    assert len(image_map) == 0


def test_image_map_insert_and_access() -> None:
    image_map = pycolmap.ImageMap()
    image = pycolmap.Image()
    image.image_id = 1
    image.name = "test.jpg"
    image_map[1] = image
    assert len(image_map) == 1
    assert image_map[1].name == "test.jpg"


@pytest.mark.parametrize(
    "get_view",
    [
        lambda r: r.image(1).camera,
        lambda r: r.image(1).frame,
        lambda r: r.frame(1).rig,
    ],
    ids=["image.camera", "image.frame", "frame.rig"],
)
def test_scene_pointer_property_keeps_reconstruction_alive(
    simple_camera: pycolmap.Camera,
    get_view: Callable[[pycolmap.Reconstruction], object],
) -> None:
    reconstruction = pycolmap.Reconstruction()
    reconstruction.add_camera_with_trivial_rig(simple_camera)
    reconstruction.add_image_with_trivial_frame(
        pycolmap.Image(name="image.jpg", image_id=1, camera_id=1)
    )
    view = get_view(reconstruction)
    reconstruction_ref = weakref.ref(reconstruction)
    del reconstruction
    gc.collect()
    assert reconstruction_ref() is not None
    del view
    gc.collect()
    assert reconstruction_ref() is None


def test_unset_image_pointer_properties() -> None:
    assert pycolmap.Image().camera is None
    assert pycolmap.Image().frame is None


def test_scene_copies_detach_borrowed_pointers() -> None:
    camera = pycolmap.Camera.create_from_model_id(
        1, pycolmap.CameraModelId.PINHOLE, 500.0, 1024, 768
    )
    rig = pycolmap.Rig(rig_id=1)
    rig.add_ref_sensor(pycolmap.sensor_t(pycolmap.SensorType.CAMERA, 1))
    frame = pycolmap.Frame(frame_id=1, rig_id=1, rig=rig)
    image = pycolmap.Image(name="image.jpg", image_id=1, camera_id=1)
    image.points2D = pycolmap.Point2DList([pycolmap.Point2D(xy=[1.0, 2.0])])
    frame.add_data_id(image.data_id)
    frame.rig_from_world = pycolmap.Rigid3d(translation=[1.0, 2.0, 3.0])
    image.camera = camera
    image.frame_id = frame.frame_id
    image.frame = frame

    copies = [
        (copy_fn(image), copy_fn(frame))
        for copy_fn in (copy.copy, copy.deepcopy)
    ]
    for image_copy, frame_copy in copies:
        assert image_copy.camera is None
        assert image_copy.frame is None
        assert frame_copy.rig is None
        assert image_copy.image_id == image.image_id
        assert image_copy.camera_id == image.camera_id
        assert image_copy.frame_id == image.frame_id
        assert image_copy.name == image.name
        np.testing.assert_array_equal(image_copy.points2D[0].xy, [1.0, 2.0])
        assert frame_copy.frame_id == frame.frame_id
        assert frame_copy.rig_id == frame.rig_id
        assert frame_copy.data_ids == frame.data_ids
        pose = frame_copy.rig_from_world
        assert pose is not None
        np.testing.assert_array_equal(pose.translation, [1.0, 2.0, 3.0])

    owner_refs = [weakref.ref(owner) for owner in (image, frame, camera, rig)]
    del image, frame, camera, rig
    gc.collect()
    assert all(owner_ref() is None for owner_ref in owner_refs)
