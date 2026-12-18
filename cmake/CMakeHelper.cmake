# SPDX-License-Identifier: BSD-3-Clause

if(POLICY CMP0043)
    cmake_policy(SET CMP0043 NEW)
endif()

if(POLICY CMP0054)
    cmake_policy(SET CMP0054 NEW)
endif()

# Avoid warning about DOWNLOAD_EXTRACT_TIMESTAMP in CMake 3.24:
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
    cmake_policy(SET CMP0135 NEW)
endif()

if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.30")
    cmake_policy(SET CMP0167 NEW)
endif()

# Determine project compiler.
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    set(IS_MSVC TRUE)
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(IS_GNU TRUE)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES ".*Clang")
    set(IS_CLANG TRUE)
endif()

# Determine project architecture.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "[ix].?86|amd64|AMD64")
    set(IS_X86 TRUE)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    set(IS_ARM64 TRUE)
endif()

# Determine project operating system.
string(REGEX MATCH "Linux" IS_LINUX ${CMAKE_SYSTEM_NAME})
string(REGEX MATCH "DragonFly|BSD" IS_BSD ${CMAKE_SYSTEM_NAME})
string(REGEX MATCH "SunOS" IS_SOLARIS ${CMAKE_SYSTEM_NAME})
if(WIN32)
    set(IS_WINDOWS TRUE BOOL INTERNAL)
endif()
if(APPLE)
    set(IS_MACOS TRUE BOOL INTERNAL)
endif()

string(TOLOWER "${CMAKE_BUILD_TYPE}" CMAKE_BUILD_TYPE_LOWER)
if(CMAKE_BUILD_TYPE_LOWER STREQUAL "debug"
   OR CMAKE_BUILD_TYPE_LOWER STREQUAL "relwithdebinfo")
    set(IS_DEBUG TRUE)
endif()

# Enable solution folders.
set_property(GLOBAL PROPERTY USE_FOLDERS ON)
set(CMAKE_TARGETS_ROOT_FOLDER "cmake")
set_property(GLOBAL PROPERTY PREDEFINED_TARGETS_FOLDER
             ${CMAKE_TARGETS_ROOT_FOLDER})
set(COLMAP_TARGETS_ROOT_FOLDER "colmap_targets")
set(COLMAP_SRC_ROOT_FOLDER "colmap_sources")

# This macro will search for source files in a given directory, will add them
# to a source group (folder within a project), and will then return paths to
# each of the found files. The usage of the macro is as follows:
# COLMAP_ADD_SOURCE_DIR(
#     <source directory to search>
#     <output variable with found source files>
#     <search expressions such as *.h *.cc>)
macro(COLMAP_ADD_SOURCE_DIR SRC_DIR SRC_VAR)
    # Create the list of expressions to be used in the search.
    set(GLOB_EXPRESSIONS "")
    foreach(ARG ${ARGN})
        list(APPEND GLOB_EXPRESSIONS ${SRC_DIR}/${ARG})
    endforeach()
    # Perform the search for the source files.
    file(GLOB ${SRC_VAR} RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
         ${GLOB_EXPRESSIONS})
    # Create the source group.
    string(REPLACE "/" "\\" GROUP_NAME ${SRC_DIR})
    source_group(${GROUP_NAME} FILES ${${SRC_VAR}})
    # Clean-up.
    unset(GLOB_EXPRESSIONS)
    unset(ARG)
    unset(GROUP_NAME)
endmacro(COLMAP_ADD_SOURCE_DIR)

# Replacement for the normal add_library() command. The syntax remains the same
# in that the first argument is the target name, and the following arguments
# are the source files to use when building the target.
# Supports TYPE argument: STATIC (default) or INTERFACE (header-only libraries).
# For INTERFACE libraries, use INTERFACE_LINK_LIBS instead of PRIVATE/PUBLIC_LINK_LIBS.
macro(COLMAP_ADD_LIBRARY)
    set(options EXPORT_PRIVATE)
    set(oneValueArgs TYPE)
    set(multiValueArgs NAME SRCS PRIVATE_LINK_LIBS PUBLIC_LINK_LIBS INTERFACE_LINK_LIBS)
    cmake_parse_arguments(COLMAP_ADD_LIBRARY "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
    if(COLMAP_ADD_LIBRARY_TYPE STREQUAL "INTERFACE")
        # Header-only library
        add_library(${COLMAP_ADD_LIBRARY_NAME} INTERFACE)
        set_target_properties(${COLMAP_ADD_LIBRARY_NAME} PROPERTIES FOLDER
            ${COLMAP_TARGETS_ROOT_FOLDER}/${FOLDER_NAME})
        target_link_libraries(${COLMAP_ADD_LIBRARY_NAME}
            INTERFACE ${COLMAP_ADD_LIBRARY_INTERFACE_LINK_LIBS})
        target_compile_definitions(${COLMAP_ADD_LIBRARY_NAME} INTERFACE ${COLMAP_COMPILE_DEFINITIONS})
    else()
        # Regular library (TYPE can be STATIC to override BUILD_SHARED_LIBS).
        add_library(${COLMAP_ADD_LIBRARY_NAME} ${COLMAP_ADD_LIBRARY_TYPE} ${COLMAP_ADD_LIBRARY_SRCS})
        if(IS_LINUX AND BUILD_SHARED_LIBS)
            set_property(TARGET ${COLMAP_ADD_LIBRARY_NAME} APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
        endif()
        set_target_properties(${COLMAP_ADD_LIBRARY_NAME} PROPERTIES FOLDER
            ${COLMAP_TARGETS_ROOT_FOLDER}/${FOLDER_NAME})
        if(CLANG_TIDY_EXE)
            set_target_properties(${COLMAP_ADD_LIBRARY_NAME}
                PROPERTIES CXX_CLANG_TIDY "${CLANG_TIDY_EXE};-header-filter=.*")
        endif()
        target_link_libraries(${COLMAP_ADD_LIBRARY_NAME}
            PRIVATE ${COLMAP_ADD_LIBRARY_PRIVATE_LINK_LIBS}
            PUBLIC ${COLMAP_ADD_LIBRARY_PUBLIC_LINK_LIBS})
        target_compile_definitions(${COLMAP_ADD_LIBRARY_NAME} PUBLIC ${COLMAP_COMPILE_DEFINITIONS})
    endif()
    if(COLMAP_ADD_LIBRARY_EXPORT_PRIVATE)
        install(TARGETS ${COLMAP_ADD_LIBRARY_NAME}
            EXPORT colmap-targets
            LIBRARY DESTINATION thirdparty/)
    endif()
endmacro(COLMAP_ADD_LIBRARY)

# Generates C++ sources from .proto files and compiles them into a static
# library with compiler warnings and clang-tidy disabled on the generated code.
function(COLMAP_ADD_PROTO_LIBRARY)
    set(options)
    set(oneValueArgs NAME PROTO_ROOT)
    set(multiValueArgs PROTOS PUBLIC_LINK_LIBS)
    cmake_parse_arguments(COLMAP_PROTO "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(_generated_srcs)
    set(_generated_hdrs)
    foreach(_proto IN LISTS COLMAP_PROTO_PROTOS)
        get_filename_component(_proto_abs "${_proto}" ABSOLUTE)
        file(RELATIVE_PATH _proto_rel "${COLMAP_PROTO_PROTO_ROOT}" "${_proto_abs}")
        string(REGEX REPLACE "\\.proto$" "" _proto_stem "${_proto_rel}")
        set(_out_cc "${CMAKE_CURRENT_BINARY_DIR}/${_proto_stem}.pb.cc")
        set(_out_h "${CMAKE_CURRENT_BINARY_DIR}/${_proto_stem}.pb.h")
        get_filename_component(_out_dir "${_out_cc}" DIRECTORY)

        add_custom_command(
            OUTPUT "${_out_cc}" "${_out_h}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${_out_dir}"
            COMMAND $<TARGET_FILE:protobuf::protoc>
                --cpp_out=${CMAKE_CURRENT_BINARY_DIR}
                -I${COLMAP_PROTO_PROTO_ROOT}
                "${_proto_abs}"
            DEPENDS "${_proto_abs}" protobuf::protoc ${COLMAP_PROTO_PUBLIC_LINK_LIBS}
            COMMENT "Generating C++ protobuf sources for ${_proto_rel}"
            VERBATIM)
        list(APPEND _generated_srcs "${_out_cc}")
        list(APPEND _generated_hdrs "${_out_h}")
    endforeach()

    add_library(${COLMAP_PROTO_NAME} STATIC ${_generated_srcs} ${_generated_hdrs})
    set_target_properties(${COLMAP_PROTO_NAME} PROPERTIES
        FOLDER ${COLMAP_TARGETS_ROOT_FOLDER}/${FOLDER_NAME}
        CXX_CLANG_TIDY "")
    # Generated protobuf code may trigger warnings under -Wall -Werror.
    target_compile_options(${COLMAP_PROTO_NAME} PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/W0>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-w>)
    # Mark the generated include dir as SYSTEM so consumers compiling with
    # -Wall -Werror do not fail on generated .pb.h headers.
    target_include_directories(${COLMAP_PROTO_NAME} SYSTEM PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>)
    target_link_libraries(${COLMAP_PROTO_NAME} PUBLIC
        protobuf::libprotobuf
        ${COLMAP_PROTO_PUBLIC_LINK_LIBS})
    install(TARGETS ${COLMAP_PROTO_NAME}
        EXPORT colmap-targets
        LIBRARY DESTINATION thirdparty/)
endfunction()

# Replacement for the normal add_executable() command. The syntax remains the
# same in that the first argument is the target name, and the following
# arguments are the source files to use when building the target.
macro(COLMAP_ADD_EXECUTABLE)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs NAME SRCS LINK_LIBS)
    cmake_parse_arguments(COLMAP_ADD_EXECUTABLE "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
    add_executable(${COLMAP_ADD_EXECUTABLE_NAME} ${COLMAP_ADD_EXECUTABLE_SRCS})
    set_target_properties(${COLMAP_ADD_EXECUTABLE_NAME} PROPERTIES FOLDER
        ${COLMAP_TARGETS_ROOT_FOLDER}/${FOLDER_NAME})
    target_link_libraries(${COLMAP_ADD_EXECUTABLE_NAME} ${COLMAP_ADD_EXECUTABLE_LINK_LIBS})
    if(VCPKG_BUILD)
        install(TARGETS ${COLMAP_ADD_EXECUTABLE_NAME} DESTINATION tools/)
    else()
        install(TARGETS ${COLMAP_ADD_EXECUTABLE_NAME} DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
    if(CLANG_TIDY_EXE)
        set_target_properties(${COLMAP_ADD_EXECUTABLE_NAME}
            PROPERTIES CXX_CLANG_TIDY "${CLANG_TIDY_EXE};-header-filter=.*")
    endif()
    target_compile_definitions(${COLMAP_ADD_EXECUTABLE_NAME} PRIVATE ${COLMAP_COMPILE_DEFINITIONS})
endmacro(COLMAP_ADD_EXECUTABLE)

# Wrapper for test executables.
macro(COLMAP_ADD_TEST)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs NAME SRCS LINK_LIBS)
    cmake_parse_arguments(COLMAP_ADD_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
    if(TESTS_ENABLED)
        # ${ARGN} will store the list of link libraries.
        set(COLMAP_ADD_TEST_TARGET "colmap_${FOLDER_NAME}_${COLMAP_ADD_TEST_NAME}")
        add_executable(${COLMAP_ADD_TEST_TARGET} ${COLMAP_ADD_TEST_SRCS})
        set_target_properties(${COLMAP_ADD_TEST_TARGET} PROPERTIES
            FOLDER ${COLMAP_TARGETS_ROOT_FOLDER}/${FOLDER_NAME}
            OUTPUT_NAME "${COLMAP_ADD_TEST_NAME}")
        if(CLANG_TIDY_EXE)
            set_target_properties(${COLMAP_ADD_TEST_TARGET}
                PROPERTIES CXX_CLANG_TIDY "${CLANG_TIDY_EXE};-header-filter=.*")
        endif()
        target_link_libraries(${COLMAP_ADD_TEST_TARGET}
            ${COLMAP_ADD_TEST_LINK_LIBS}
            colmap_gtest_main)
        add_test(NAME "${FOLDER_NAME}/${COLMAP_ADD_TEST_NAME}" COMMAND $<TARGET_FILE:${COLMAP_ADD_TEST_TARGET}>)
        if(IS_MSVC)
            install(TARGETS ${COLMAP_ADD_TEST_TARGET} DESTINATION ${CMAKE_INSTALL_BINDIR})
        endif()
        target_compile_definitions(${COLMAP_ADD_TEST_TARGET} PRIVATE ${COLMAP_COMPILE_DEFINITIONS})
    endif()
endmacro(COLMAP_ADD_TEST)
