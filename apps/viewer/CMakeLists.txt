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

target_link_libraries(raylidar_viewer PRIVATE raylidar_simulation glfw glm::glm)
target_compile_definitions(raylidar_viewer PRIVATE GLFW_INCLUDE_NONE)

raylidar_add_shaders(raylidar_viewer_shaders "${PROJECT_SOURCE_DIR}/shaders/viewer"
                    "${PROJECT_BINARY_DIR}/shaders/viewer")
add_dependencies(raylidar_viewer raylidar_viewer_shaders)
