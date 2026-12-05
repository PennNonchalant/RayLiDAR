add_executable(raylidar_gaussian_load_test GaussianLoad.cpp)
target_link_libraries(raylidar_gaussian_load_test PRIVATE raylidar_simulation)
add_test(NAME gaussian_load COMMAND raylidar_gaussian_load_test)
set_tests_properties(gaussian_load PROPERTIES TIMEOUT 30)

add_executable(raylidar_scan_test Scan.cpp)
target_link_libraries(raylidar_scan_test PRIVATE raylidar::raylidar)
add_dependencies(raylidar_scan_test raylidar_shaders)
add_test(NAME public_scan COMMAND raylidar_scan_test "${SHADER_BINARY_DIR}")
set_tests_properties(public_scan PROPERTIES
    TIMEOUT 30
    LABELS "gpu;vulkan"
    FAIL_REGULAR_EXPRESSION "\\[Vulkan\\]\\[error\\]"
)
