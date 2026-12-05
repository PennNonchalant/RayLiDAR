find_package(Vulkan REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)

add_executable(raylidar_viewer
    main.cpp
    Camera.cpp
    CameraController.cpp
    Lidar.cpp
    Mesh.cpp
    Renderer.cpp
    Scene.cpp
    Splats.cpp
    Swapchain.cpp
)

target_link_libraries(raylidar_viewer PRIVATE raylidar::raylidar raylidar_vulkan glfw glm::glm nlohmann_json::nlohmann_json
    "$<LINK_ONLY:Vulkan::Vulkan>")
target_include_directories(raylidar_viewer SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/third_party/vulkan_radix_sort")
set_source_files_properties(Splats.cpp PROPERTIES COMPILE_DEFINITIONS VRDX_IMPLEMENTATION)
target_compile_definitions(raylidar_viewer PRIVATE GLFW_INCLUDE_NONE)
if(WIN32)
    target_compile_definitions(raylidar_viewer PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(MINGW)
    target_link_options(raylidar_viewer PRIVATE -municode)
endif()

get_property(viewer_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
set(viewer_runtime_directory "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
if(viewer_multi_config)
    string(APPEND viewer_runtime_directory "/$<CONFIG>")
endif()
raylidar_add_shaders(raylidar_viewer_shaders "${PROJECT_SOURCE_DIR}/shaders/viewer"
                    "${viewer_runtime_directory}/shaders/viewer")
add_dependencies(raylidar_viewer raylidar_viewer_shaders raylidar_shaders)

if(viewer_multi_config)
    set(viewer_scan_shaders)
    foreach(shader IN ITEMS LidarRayGen.spv LidarTrace.spv GaussianProxy.spv GaussianTrace.spv)
        set(source "${SHADER_BINARY_DIR}/${shader}")
        set(output "${viewer_runtime_directory}/shaders/${shader}")
        add_custom_command(
            OUTPUT "${output}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${viewer_runtime_directory}/shaders"
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${source}" "${output}"
            DEPENDS raylidar_shaders "${source}"
            VERBATIM)
        list(APPEND viewer_scan_shaders "${output}")
    endforeach()
    add_custom_target(raylidar_viewer_scan_shaders DEPENDS ${viewer_scan_shaders})
    add_dependencies(raylidar_viewer raylidar_viewer_scan_shaders)
endif()
