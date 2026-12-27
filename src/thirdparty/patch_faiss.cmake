# SPDX-License-Identifier: BSD-3-Clause

# Patch fetched FAISS v1.16.1 sources for cross-platform compatibility:
# 1. Missing <cstddef> in OptimalKMeans.h on GCC 12 (upstream PR #6046,
#    merged after v1.16.1).
# 2. MSVC C++17 fallback for faiss::detail::atomic_fetch_add_relaxed in
#    platform_macros.h (upstream PR #5880 assumes C++20 std::atomic_ref or
#    GCC/Clang __atomic_* builtins, breaking C++17 MSVC consumers).

if(NOT DEFINED FAISS_SOURCE_DIR)
    message(FATAL_ERROR "FAISS_SOURCE_DIR must be defined")
endif()

# 1. Fix missing <cstddef> in OptimalKMeans.h (upstream faiss#6046).
set(_optimal_kmeans_h
    "${FAISS_SOURCE_DIR}/faiss/impl/optimal_kmeans/OptimalKMeans.h")
if(EXISTS "${_optimal_kmeans_h}")
    file(READ "${_optimal_kmeans_h}" _content)
    if(NOT _content MATCHES "#include <cstddef>")
        string(REPLACE
            "#include <cstdint>"
            "#include <cstddef>\n#include <cstdint>"
            _patched
            "${_content}")
        if(_patched STREQUAL _content)
            message(FATAL_ERROR
                    "Failed to patch ${_optimal_kmeans_h}: anchor not found")
        endif()
        file(WRITE "${_optimal_kmeans_h}" "${_patched}")
        message(STATUS "Patched FAISS OptimalKMeans.h (<cstddef>)")
    endif()
endif()

# 2. Add MSVC C++17 fallback for atomic_fetch_add_relaxed in platform_macros.h.
set(_platform_macros_h "${FAISS_SOURCE_DIR}/faiss/impl/platform_macros.h")
if(EXISTS "${_platform_macros_h}")
    file(READ "${_platform_macros_h}" _content)
    if(NOT _content MATCHES "_InterlockedCompareExchange64")
        if(NOT _content MATCHES "#include <cstring>")
            string(REPLACE
                "#include <cstdio>"
                "#include <cstdio>\n#include <cstring>"
                _content
                "${_content}")
        endif()
        set(_anchor
            "#if defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L\n    std::atomic_ref<T>(target).fetch_add(value, std::memory_order_relaxed);\n#else")
        set(_replacement
            "#if defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L\n    std::atomic_ref<T>(target).fetch_add(value, std::memory_order_relaxed);\n#elif defined(_MSC_VER) && !defined(__clang__)\n    if constexpr (std::is_floating_point_v<T>) {\n        if constexpr (sizeof(T) == 8) {\n            long long expected = _InterlockedCompareExchange64(\n                    reinterpret_cast<volatile long long*>(&target), 0, 0);\n            while (true) {\n                T cur;\n                std::memcpy(&cur, &expected, sizeof(T));\n                T next = cur + value;\n                long long desired;\n                std::memcpy(&desired, &next, sizeof(T));\n                long long prev = _InterlockedCompareExchange64(\n                        reinterpret_cast<volatile long long*>(&target),\n                        desired,\n                        expected);\n                if (prev == expected) {\n                    break;\n                }\n                expected = prev;\n            }\n        } else {\n            static_assert(sizeof(T) == 4, \"Unsupported floating-point size\");\n            long expected = _InterlockedCompareExchange(\n                    reinterpret_cast<volatile long*>(&target), 0, 0);\n            while (true) {\n                T cur;\n                std::memcpy(&cur, &expected, sizeof(T));\n                T next = cur + value;\n                long desired;\n                std::memcpy(&desired, &next, sizeof(T));\n                long prev = _InterlockedCompareExchange(\n                        reinterpret_cast<volatile long*>(&target),\n                        desired,\n                        expected);\n                if (prev == expected) {\n                    break;\n                }\n                expected = prev;\n            }\n        }\n    } else if constexpr (sizeof(T) == 8) {\n        _InterlockedExchangeAdd64(\n                reinterpret_cast<volatile long long*>(&target),\n                static_cast<long long>(value));\n    } else {\n        static_assert(sizeof(T) == 4, \"Unsupported integer size\");\n        _InterlockedExchangeAdd(\n                reinterpret_cast<volatile long*>(&target),\n                static_cast<long>(value));\n    }\n#else")
        string(REPLACE "${_anchor}" "${_replacement}" _patched "${_content}")
        if(_patched STREQUAL _content)
            message(FATAL_ERROR
                    "Failed to patch ${_platform_macros_h}: anchor not found")
        endif()
        file(WRITE "${_platform_macros_h}" "${_patched}")
        message(STATUS "Patched FAISS platform_macros.h (MSVC C++17 atomics)")
    endif()
endif()
