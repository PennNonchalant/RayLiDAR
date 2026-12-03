find_package(Vulkan REQUIRED)

add_library(raylidar_rt STATIC
    AccelerationStructure.cpp
    ASBuilder.cpp
    MeshScene.cpp
    RayQueryTracer.cpp
    GaussianScene.cpp
    GaussianMorton.cpp
)
set_source_files_properties(GaussianMorton.cpp PROPERTIES COMPILE_DEFINITIONS VRDX_IMPLEMENTATION)

target_compile_features(raylidar_rt PUBLIC cxx_std_20)

target_include_directories(raylidar_rt PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>"
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
)
target_include_directories(raylidar_rt SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/third_party/vulkan_radix_sort")

target_link_libraries(raylidar_rt PUBLIC
    raylidar_vulkan
    PRIVATE "$<LINK_ONLY:Vulkan::Vulkan>"
)

set_target_properties(raylidar_rt PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

target_precompile_headers(raylidar_rt PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../pch.h"
)
