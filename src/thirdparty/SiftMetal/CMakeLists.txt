# SPDX-License-Identifier: MIT
# SiftMetal - Metal-accelerated SIFT feature extraction.
#
# The Metal shaders are compiled to a .metallib at build time and embedded into
# the host library, so the resulting binary does not depend on the location of
# the build tree or an installed .metallib file.

set(SIFT_METAL_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(SIFT_METAL_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")

set(METAL_SHADERS
    ${SIFT_METAL_SHADER_DIR}/BilinearUpScale.metal
    ${SIFT_METAL_SHADER_DIR}/Convolution.metal
    ${SIFT_METAL_SHADER_DIR}/ConvolutionSeries.metal
    ${SIFT_METAL_SHADER_DIR}/NearestNeighborDownScale.metal
    ${SIFT_METAL_SHADER_DIR}/SIFTDescriptor.metal
    ${SIFT_METAL_SHADER_DIR}/SIFTExtrema.metal
    ${SIFT_METAL_SHADER_DIR}/SIFTGradient.metal
    ${SIFT_METAL_SHADER_DIR}/SIFTInterpolate.metal
    ${SIFT_METAL_SHADER_DIR}/SIFTOrientation.metal
    ${SIFT_METAL_SHADER_DIR}/Subtract.metal
)

set(METALLIB_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/sift.metallib")

set(AIR_FILES)
foreach(SHADER ${METAL_SHADERS})
    get_filename_component(SHADER_NAME ${SHADER} NAME_WE)
    set(AIR_FILE "${CMAKE_CURRENT_BINARY_DIR}/${SHADER_NAME}.air")
    add_custom_command(
        OUTPUT ${AIR_FILE}
        COMMAND ${XCRUN_EXECUTABLE} -sdk macosx metal
            -c ${SHADER}
            -o ${AIR_FILE}
            -I ${SIFT_METAL_INCLUDE_DIR}
            -I ${SIFT_METAL_SHADER_DIR}
        DEPENDS ${SHADER}
        COMMENT "Compiling Metal shader ${SHADER_NAME}.metal"
        VERBATIM
    )
    list(APPEND AIR_FILES ${AIR_FILE})
endforeach()

add_custom_command(
    OUTPUT ${METALLIB_OUTPUT}
    COMMAND ${XCRUN_EXECUTABLE} -sdk macosx metallib ${AIR_FILES}
        -o ${METALLIB_OUTPUT}
    DEPENDS ${AIR_FILES}
    COMMENT "Linking Metal library sift.metallib"
    VERBATIM
)

set(METALLIB_HEADER "${CMAKE_CURRENT_BINARY_DIR}/SiftMetalLibrary.h")
add_custom_command(
    OUTPUT ${METALLIB_HEADER}
    COMMAND ${CMAKE_COMMAND}
        -DINPUT=${METALLIB_OUTPUT}
        -DOUTPUT=${METALLIB_HEADER}
        -DSYMBOL=kSiftMetalLibrary
        -P ${CMAKE_CURRENT_SOURCE_DIR}/embed_metallib.cmake
    DEPENDS ${METALLIB_OUTPUT}
    COMMENT "Embedding Metal library into SiftMetal"
    VERBATIM
)

COLMAP_ADD_LIBRARY(
    NAME colmap_sift_metal
    SRCS
        SiftMetal.h SiftMetal.mm
        ${METALLIB_HEADER}
    PUBLIC_LINK_LIBS
        "-framework Metal"
        "-framework Foundation"
)

target_include_directories(colmap_sift_metal
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<BUILD_INTERFACE:${SIFT_METAL_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}
)

target_compile_options(colmap_sift_metal
    PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
