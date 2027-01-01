// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/inertial/imu_edges.h"

#include "pycolmap/helpers.h"
#include "pycolmap/pybind11_extension.h"
#include "pycolmap/scene/types.h"
#include "pycolmap/utils.h"

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

using namespace colmap;
using namespace pybind11::literals;
namespace py = pybind11;

void BindImuEdges(py::module& m) {
  m.def("select_imu_state_frames",
        &SelectImuStateFrames,
        "imu_data"_a,
        "frame_ids"_a,
        "state_time_step"_a,
        "Select the frames that carry an IMU state: the frames with a "
        "timestamp, sorted by time and at least state_time_step seconds "
        "apart (within 1%). A step of 0 keeps every frame.");

  py::classh<ImuEdge> PyImuEdge(m, "ImuEdge");
  PyImuEdge.def(py::init<>())
      .def_readwrite("frame_id1", &ImuEdge::frame_id1)
      .def_readwrite("frame_id2", &ImuEdge::frame_id2)
      .def_readwrite(
          "data", &ImuEdge::data, "Preintegrated data between the two frames.")
      .def_readwrite("integrator",
                     &ImuEdge::integrator,
                     "The integrator that produced the data. It keeps the "
                     "raw measurements for re-integration.")
      .def("__repr__", [](const ImuEdge& e) {
        return "ImuEdge(frame_id1=" + std::to_string(e.frame_id1) +
               ", frame_id2=" + std::to_string(e.frame_id2) +
               ", delta_t=" + std::to_string(e.data.delta_t) + ")";
      });

  py::classh<RigImuEdges> PyRigImuEdges(m, "RigImuEdges");
  PyRigImuEdges.def(py::init<>())
      .def_readwrite("rig_id", &RigImuEdges::rig_id)
      .def_readwrite("imu_from_rig",
                     &RigImuEdges::imu_from_rig,
                     "Metric pose of the IMU on the rig.")
      .def_readwrite("edges", &RigImuEdges::edges)
      .def("__repr__", [](const RigImuEdges& e) {
        return "RigImuEdges(rig_id=" + std::to_string(e.rig_id) +
               ", num_edges=" + std::to_string(e.edges.size()) + ")";
      });

  m.def("preintegrate_imu_edges",
        &PreintegrateImuEdges,
        "imu_data"_a,
        "state_frame_ids"_a,
        "options"_a = ImuPreintegrationOptions(),
        "linearization_biases"_a = Eigen::Vector6d(Eigen::Vector6d::Zero()),
        "Preintegrate the IMU between consecutive state frames (sorted by "
        "time). Pairs not covered by the measurements get no edge.");
}
