#include "Camera.h"

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/trigonometric.hpp>

#include <cmath>

namespace raylidar::viewer
{
glm::vec3 Camera::Forward() const noexcept
{
    const float horizontal = std::cos(Pitch);
    return {horizontal * std::cos(Yaw), horizontal * std::sin(Yaw), std::sin(Pitch)};
}

glm::mat4 Camera::ViewProjectionMatrix(float aspectRatio) const
{
    const auto view = glm::lookAtRH(Position, Position + Forward(), glm::vec3{0.0f, 0.0f, 1.0f});
    auto projection = glm::perspectiveRH_ZO(glm::radians(45.0f), aspectRatio, NearPlane, FarPlane);
    projection[1][1] = -projection[1][1];
    return projection * view;
}
} // namespace raylidar::viewer
