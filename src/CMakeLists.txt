add_library(raylidar SHARED)
add_library(raylidar::raylidar ALIAS raylidar)

add_subdirectory(vulkan)
add_subdirectory(rt)
add_subdirectory(simulation)

target_sources(raylidar PRIVATE
    Simulator.cpp
    vulkan/VulkanContext.cpp
)

target_compile_definitions(raylidar PRIVATE
    RAYLIDAR_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
    RAYLIDAR_VERSION_MINOR=${PROJECT_VERSION_MINOR}
    RAYLIDAR_VERSION_PATCH=${PROJECT_VERSION_PATCH}
)

target_link_libraries(raylidar PRIVATE
    raylidar_vulkan
    raylidar_rt
    raylidar_simulation
)
target_link_libraries(raylidar PUBLIC Vulkan::Headers GPUOpen::VulkanMemoryAllocator)

target_compile_features(raylidar PUBLIC cxx_std_20)

set_target_properties(raylidar PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

include(GenerateExportHeader)

generate_export_header(raylidar
    EXPORT_FILE_NAME
        "${PROJECT_BINARY_DIR}/include/raylidar/export.h"
)

target_include_directories(raylidar PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_BINARY_DIR}/include"
)

target_precompile_headers(raylidar PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/pch.h"
)
