#include "Camera.h"

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/trigonometric.hpp>

#include <cmath>

namespace raylidar::viewer
{
glm::mat4 Camera::ViewProjectionMatrix(float aspectRatio) const
{
    const float horizontal = std::cos(Pitch);
    const glm::vec3 forward{horizontal * std::cos(Yaw), horizontal * std::sin(Yaw), std::sin(Pitch)};
    const auto view = glm::lookAtRH(Position, Position + forward, glm::vec3{0.0f, 0.0f, 1.0f});
    auto projection = glm::perspectiveRH_ZO(glm::radians(45.0f), aspectRatio, NearPlane, FarPlane);
    projection[1][1] = -projection[1][1];
    return projection * view;
}
} // namespace raylidar::viewer
