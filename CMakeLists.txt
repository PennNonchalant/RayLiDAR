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
add_subdirectory(apps/cli)

include(cmake/SlangShaders.cmake)

set(SHADER_SOURCE_DIR "${PROJECT_SOURCE_DIR}/shaders")
set(SHADER_BINARY_DIR "${PROJECT_BINARY_DIR}/shaders")
raylidar_add_shaders(raylidar_shaders "${SHADER_SOURCE_DIR}" "${SHADER_BINARY_DIR}")

if(RAYLIDAR_BUILD_VIEWER)
    add_subdirectory(apps/viewer)
endif()

add_executable(raylidar_smoke
    apps/smoke/main.cpp
)

target_link_libraries(raylidar_smoke PRIVATE
    raylidar_vulkan
    raylidar_rt
)

add_executable(raylidar_lidar_test
    apps/lidar_test/main.cpp
)

target_link_libraries(raylidar_lidar_test PRIVATE
    raylidar_simulation
)

add_executable(raylidar_api_test
    apps/api_test/main.cpp
)

target_link_libraries(raylidar_api_test PRIVATE
    raylidar::raylidar
)

add_executable(raylidar_kitti_eval
    apps/kitti_eval/main.cpp
    apps/kitti_eval/Report.cpp
)

target_link_libraries(raylidar_kitti_eval PRIVATE
    raylidar::raylidar
    raylidar_simulation
)

set(warning_targets raylidar_vulkan raylidar_rt raylidar_simulation raylidar raylidar_cli raylidar_smoke
                    raylidar_lidar_test raylidar_kitti_eval raylidar_api_test)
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

add_dependencies(raylidar_smoke raylidar_shaders)
add_dependencies(raylidar_lidar_test raylidar_shaders)
add_dependencies(raylidar_kitti_eval raylidar_shaders)
add_dependencies(raylidar_api_test raylidar_shaders)

add_test(
    NAME vulkan_context_smoke
    COMMAND raylidar_smoke 
        "${SHADER_BINARY_DIR}/Smoke.spv" 
        "${SHADER_BINARY_DIR}/RayQuerySmoke.spv"
        "${SHADER_BINARY_DIR}/GaussianTrace.spv"
)

set_tests_properties(vulkan_context_smoke PROPERTIES
    TIMEOUT 30
    LABELS "gpu;vulkan"
    FAIL_REGULAR_EXPRESSION "\\[Vulkan\\]\\[error\\]"
)

add_test(NAME lidar_sensor COMMAND raylidar_lidar_test sensor)

set_tests_properties(lidar_sensor PROPERTIES
    TIMEOUT 30
)

add_test(NAME lidar_trust COMMAND raylidar_lidar_test trust)

set_tests_properties(lidar_trust PROPERTIES
    TIMEOUT 30
)

add_test(NAME lidar_gaussian_load COMMAND raylidar_lidar_test gaussian-load)

set_tests_properties(lidar_gaussian_load PROPERTIES
    TIMEOUT 30
)

add_test(
    NAME lidar_wall
    COMMAND raylidar_lidar_test wall "${SHADER_BINARY_DIR}/LidarTrace.spv"
)

set_tests_properties(lidar_wall PROPERTIES
    TIMEOUT 30
    LABELS "gpu;vulkan"
    FAIL_REGULAR_EXPRESSION "\\[Vulkan\\]\\[error\\]"
)

add_test(
    NAME lidar_wall_gpu
    COMMAND raylidar_lidar_test wall-gpu "${SHADER_BINARY_DIR}/LidarTrace.spv" "${SHADER_BINARY_DIR}/LidarRayGen.spv"
)

set_tests_properties(lidar_wall_gpu PROPERTIES
    TIMEOUT 30
    LABELS "gpu;vulkan"
    FAIL_REGULAR_EXPRESSION "\\[Vulkan\\]\\[error\\]"
)

add_test(
    NAME lidar_raygen
    COMMAND raylidar_lidar_test raygen "${SHADER_BINARY_DIR}/LidarRayGen.spv"
)

set_tests_properties(lidar_raygen PROPERTIES
    TIMEOUT 30
    LABELS "gpu;vulkan"
    FAIL_REGULAR_EXPRESSION "\\[Vulkan\\]\\[error\\]"
)

add_test(
    NAME api_wall
    COMMAND raylidar_api_test "${SHADER_BINARY_DIR}/LidarTrace.spv"
)

set_tests_properties(api_wall PROPERTIES
    TIMEOUT 30
    LABELS "gpu;vulkan"
    FAIL_REGULAR_EXPRESSION "\\[Vulkan\\]\\[error\\]"
)
