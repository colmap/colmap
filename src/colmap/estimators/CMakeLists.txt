# SPDX-License-Identifier: BSD-3-Clause

set(FOLDER_NAME "estimators")

add_subdirectory(cost_functions)
add_subdirectory(solvers)

set(ESTIMATORS_SRCS
    alignment.h alignment.cc
    bundle_adjustment.h bundle_adjustment.cc
    bundle_adjustment_arael.h bundle_adjustment_arael.cc
    bundle_adjustment_caspar.h bundle_adjustment_caspar.cc
    bundle_adjustment_ceres.h bundle_adjustment_ceres.cc
    ceres_loss_function.h ceres_loss_function.cc
    coordinate_frame.h coordinate_frame.cc
    covariance.h covariance.cc
    fundamental_matrix_degensac.h fundamental_matrix_degensac.cc
    generalized_pose.h generalized_pose.cc
    global_positioning.h global_positioning.cc
    gravity_refinement.h gravity_refinement.cc
    pose.h pose.cc
    rotation_averaging.h rotation_averaging.cc
    rotation_averaging_ceres.h rotation_averaging_ceres.cc
    rotation_averaging_l1_irls.h rotation_averaging_l1_irls.cc
    triangulation.h triangulation.cc
    two_view_geometry.h two_view_geometry.cc
    two_view_rotation_covariance.h two_view_rotation_covariance.cc
    view_graph_calibration.h view_graph_calibration.cc
)

COLMAP_ADD_LIBRARY(
    NAME colmap_estimators
    SRCS ${ESTIMATORS_SRCS}
    PUBLIC_LINK_LIBS
        colmap_util
        colmap_math
        colmap_feature_types
        colmap_geometry
        colmap_sensor
        colmap_image
        colmap_scene
        colmap_optim
        colmap_estimators_cost_functions
        colmap_estimators_solvers
        Eigen3::Eigen
        Ceres::ceres
        PoseLib::PoseLib
)

if(CASPAR_ENABLED)
    target_link_libraries(colmap_estimators PUBLIC caspar_lib_core)
endif()

if(ARAEL_ENABLED)
    # Only the adjuster sees the model and the options it is built with; others
    # ask at run time (IsAraelAvailable, IsAraelF32Available).
    set_property(SOURCE bundle_adjustment_arael.cc
        APPEND PROPERTY COMPILE_DEFINITIONS ARAEL_ENABLED)
    # arael/cxx/CMakeLists.txt is generated and reads ARAEL_FEATURES, the
    # optional models of the crate, and ARAEL_GPU, the GPU runtimes. A runtime
    # is loaded when a solve first asks for its GPU, so the build needs neither
    # a CUDA toolkit nor ROCm.
    find_program(CARGO_EXECUTABLE cargo REQUIRED)
    if(ARAEL_F32)
        set(ARAEL_FEATURES "f32" CACHE INTERNAL "")
        set_property(SOURCE bundle_adjustment_arael.cc
            APPEND PROPERTY COMPILE_DEFINITIONS ARAEL_F32_ENABLED)
    else()
        set(ARAEL_FEATURES "" CACHE INTERNAL "")
    endif()
    string(TOLOWER "${ARAEL_GPU}" ARAEL_GPU)
    if(ARAEL_GPU STREQUAL "auto")
        if(APPLE)
            set(ARAEL_GPU "metal")
        else()
            set(ARAEL_GPU "cuda,hip")
        endif()
    elseif(ARAEL_GPU STREQUAL "none")
        set(ARAEL_GPU "")
    endif()
    add_subdirectory(arael/cxx)
    # The cargo-built library is an imported target, which cannot be exported.
    # Wrap it in an interface library that links the imported target in the
    # build tree and the installed archive, with the same system libraries and
    # link options, after install.
    get_target_property(_arael_lib arael_colmap_arael IMPORTED_LOCATION)
    get_filename_component(_arael_lib_name ${_arael_lib} NAME)
    set(_arael_install_dir ${CMAKE_INSTALL_LIBDIR})
    if(NOT IS_ABSOLUTE "${_arael_install_dir}")
        set(_arael_install_dir "$<INSTALL_PREFIX>/${_arael_install_dir}")
    endif()
    add_library(colmap_arael INTERFACE)
    target_link_libraries(colmap_arael INTERFACE
        $<BUILD_INTERFACE:arael::colmap_arael>
        $<INSTALL_INTERFACE:${_arael_install_dir}/${_arael_lib_name}>)
    get_target_property(_arael_system_libs
        arael_colmap_arael INTERFACE_LINK_LIBRARIES)
    if(_arael_system_libs)
        foreach(_arael_system_lib IN LISTS _arael_system_libs)
            target_link_libraries(colmap_arael INTERFACE
                "$<INSTALL_INTERFACE:${_arael_system_lib}>")
        endforeach()
    endif()
    get_target_property(_arael_link_options
        arael_colmap_arael INTERFACE_LINK_OPTIONS)
    if(_arael_link_options)
        foreach(_arael_link_option IN LISTS _arael_link_options)
            target_link_options(colmap_arael INTERFACE
                "$<INSTALL_INTERFACE:${_arael_link_option}>")
        endforeach()
    endif()
    install(FILES ${_arael_lib} DESTINATION ${CMAKE_INSTALL_LIBDIR})
    target_link_libraries(colmap_estimators PUBLIC colmap_arael)
endif()

if(CUDA_ENABLED)
    target_link_libraries(colmap_estimators PUBLIC colmap_util_cuda)
endif()

COLMAP_ADD_TEST(
    NAME alignment_test
    SRCS alignment_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME bundle_adjustment_test
    SRCS bundle_adjustment_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME bundle_adjustment_ceres_test
    SRCS bundle_adjustment_ceres_test.cc
    LINK_LIBS colmap_estimators
)
if(CASPAR_ENABLED)
    COLMAP_ADD_TEST(
        NAME bundle_adjustment_caspar_test
        SRCS bundle_adjustment_caspar_test.cc
        LINK_LIBS colmap_estimators
    )
endif()
if(ARAEL_ENABLED)
    COLMAP_ADD_TEST(
        NAME bundle_adjustment_arael_test
        SRCS bundle_adjustment_arael_test.cc
        LINK_LIBS colmap_estimators
    )
    # The test checks that the solver has the configured GPU runtimes.
    string(REPLACE ";" "," _arael_gpu_runtimes "${ARAEL_GPU}")
    set_property(SOURCE bundle_adjustment_arael_test.cc
        APPEND PROPERTY COMPILE_DEFINITIONS
        ARAEL_GPU_RUNTIMES="${_arael_gpu_runtimes}")
endif()
COLMAP_ADD_TEST(
    NAME ceres_loss_function_test
    SRCS ceres_loss_function_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME coordinate_frame_test
    SRCS coordinate_frame_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME covariance_test
    SRCS covariance_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME fundamental_matrix_degensac_test
    SRCS fundamental_matrix_degensac_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME generalized_pose_test
    SRCS generalized_pose_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME pose_test
    SRCS pose_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME two_view_geometry_test
    SRCS two_view_geometry_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME two_view_rotation_covariance_test
    SRCS two_view_rotation_covariance_test.cc
    LINK_LIBS colmap_estimators
)
COLMAP_ADD_TEST(
    NAME view_graph_calibration_test
    SRCS view_graph_calibration_test.cc
    LINK_LIBS colmap_estimators
)

COLMAP_ADD_TEST(
    NAME rotation_averaging_test
    SRCS rotation_averaging_test.cc
    LINK_LIBS colmap_estimators
)

COLMAP_ADD_TEST(
    NAME rotation_averaging_ceres_test
    SRCS rotation_averaging_ceres_test.cc
    LINK_LIBS colmap_estimators
)

COLMAP_ADD_TEST(
    NAME gravity_refinement_test
    SRCS gravity_refinement_test.cc
    LINK_LIBS colmap_estimators
)

COLMAP_ADD_TEST(
    NAME global_positioning_test
    SRCS global_positioning_test.cc
    LINK_LIBS colmap_estimators
)
