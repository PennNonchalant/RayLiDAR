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
    Swapchain.cpp
)

target_link_libraries(raylidar_viewer PRIVATE raylidar_simulation glfw glm::glm nlohmann_json::nlohmann_json)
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
add_dependencies(raylidar_viewer raylidar_viewer_shaders)
