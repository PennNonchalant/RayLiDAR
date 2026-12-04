#include "Camera.h"

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/geometric.hpp>
#include <glm/trigonometric.hpp>

#include <cmath>

namespace raylidar::viewer
{
glm::vec3 Camera::Forward() const noexcept
{
    const float horizontal = std::cos(Pitch);
    return {horizontal * std::cos(Yaw), horizontal * std::sin(Yaw), std::sin(Pitch)};
}

glm::vec3 Camera::Right() const noexcept
{
    return {std::sin(Yaw), -std::cos(Yaw), 0.0f};
}

glm::mat4 Camera::ViewProjectionMatrix(float aspectRatio) const
{
    const auto forward = Forward();
    const auto viewRotation = glm::lookAtRH(glm::vec3{0.0f}, forward, glm::cross(Right(), forward));
    auto projection = glm::perspectiveRH_ZO(FieldOfViewY, aspectRatio, NearPlane, FarPlane);
    projection[1][1] = -projection[1][1];
    projection[2][1] = -PrincipalOffsetY;
    return glm::translate(projection * viewRotation, -Position);
}
} // namespace raylidar::viewer
