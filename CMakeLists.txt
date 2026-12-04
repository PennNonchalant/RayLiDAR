cmake_minimum_required(VERSION 3.29)

option(RAYLIDAR_BUILD_VIEWER "Build the Vulkan Viewer" OFF)
if(RAYLIDAR_BUILD_VIEWER)
    list(APPEND VCPKG_MANIFEST_FEATURES viewer)
endif()

project(RayLiDAR VERSION 0.1.0 LANGUAGES CXX)

if(WIN32 AND NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR
        "RayLiDAR requires a 64-bit Windows build. Initialize the VS Developer "
        "PowerShell with -Arch amd64 -HostArch amd64, then run "
        "cmake --fresh --preset windows-debug.")
endif()

set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")


find_package(VulkanHeaders 1.4 CONFIG REQUIRED)
find_package(VulkanMemoryAllocator CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)

enable_testing()
add_subdirectory(src)

include(cmake/SlangShaders.cmake)

set(SHADER_SOURCE_DIR "${PROJECT_SOURCE_DIR}/shaders")
set(SHADER_BINARY_DIR "${PROJECT_BINARY_DIR}/shaders")
raylidar_add_shaders(raylidar_shaders "${SHADER_SOURCE_DIR}" "${SHADER_BINARY_DIR}")

if(RAYLIDAR_BUILD_VIEWER)
    add_subdirectory(apps/viewer)
endif()

add_executable(raylidar_kitti_eval
    apps/kitti_eval/main.cpp
    apps/kitti_eval/Report.cpp
)

target_link_libraries(raylidar_kitti_eval PRIVATE
    raylidar::raylidar
    raylidar_simulation
)

add_dependencies(raylidar_kitti_eval raylidar_shaders)
add_subdirectory(tests)

set(warning_targets raylidar_vulkan raylidar_rt raylidar_simulation raylidar raylidar_kitti_eval
                    raylidar_gaussian_load_test raylidar_scan_test)
if(RAYLIDAR_BUILD_VIEWER)
    list(APPEND warning_targets raylidar_viewer)
endif()

foreach(target IN LISTS warning_targets)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /EHsc /utf-8)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endforeach()
