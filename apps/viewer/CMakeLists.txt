find_package(glfw3 CONFIG REQUIRED)

add_executable(raylidar_viewer
    main.cpp
    Renderer.cpp
    Swapchain.cpp
)

target_link_libraries(raylidar_viewer PRIVATE raylidar_vulkan glfw)
target_compile_definitions(raylidar_viewer PRIVATE GLFW_INCLUDE_NONE)
