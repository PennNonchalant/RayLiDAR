#pragma once
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>

namespace raylidar::viewer
{
struct Camera
{
    glm::vec3 Position{0.0f};
    float Yaw = 0.0f;
    float Pitch = 0.0f;
    float NearPlane = 0.1f;
    float FarPlane = 1000.0f;
    float FieldOfViewY = 0.785398163f;
    float PrincipalOffsetY = 0.0f;

    [[nodiscard]]
    glm::vec3 Forward() const noexcept;

    [[nodiscard]]
    glm::vec3 Right() const noexcept;

    [[nodiscard]]
    glm::mat4 ViewProjectionMatrix(float aspectRatio) const;
};
} // namespace raylidar::viewer
