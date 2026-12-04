#include "CameraController.h"

#include "Camera.h"

#include <GLFW/glfw3.h>
#include <glm/geometric.hpp>
#include <glm/trigonometric.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace raylidar::viewer
{
void CameraController::Update(GLFWwindow &window, float deltaSeconds, Camera &camera)
{
    constexpr float mouseSensitivity = 0.004f;
    constexpr float pitchLimit = glm::radians(89.0f);
    const bool focused = glfwGetWindowAttrib(&window, GLFW_FOCUSED) == GLFW_TRUE;
    const bool dragging = focused && glfwGetMouseButton(&window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    if (dragging != m_dragging)
    {
        glfwSetInputMode(&window, GLFW_CURSOR, dragging ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
    }

    if (dragging)
    {
        double cursorX = 0.0;
        double cursorY = 0.0;
        glfwGetCursorPos(&window, &cursorX, &cursorY);
        if (m_dragging)
        {
            const auto deltaX = static_cast<float>(cursorX - m_cursorX);
            const auto deltaY = static_cast<float>(cursorY - m_cursorY);
            camera.Yaw = std::remainder(camera.Yaw - mouseSensitivity * deltaX, 2.0f * std::numbers::pi_v<float>);
            camera.Pitch = std::clamp(camera.Pitch - mouseSensitivity * deltaY, -pitchLimit, pitchLimit);
        }
        m_cursorX = cursorX;
        m_cursorY = cursorY;
    }
    m_dragging = dragging;
    if (!focused)
    {
        return;
    }

    const auto forward = static_cast<float>(glfwGetKey(&window, GLFW_KEY_W) - glfwGetKey(&window, GLFW_KEY_S));
    const auto strafe = static_cast<float>(glfwGetKey(&window, GLFW_KEY_D) - glfwGetKey(&window, GLFW_KEY_A));
    const auto lift = static_cast<float>(glfwGetKey(&window, GLFW_KEY_E) - glfwGetKey(&window, GLFW_KEY_Q));
    const bool fast = glfwGetKey(&window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                      glfwGetKey(&window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
    constexpr glm::vec3 worldUp{0.0f, 0.0f, 1.0f};
    constexpr float metersPerSecond = 15.0f;
    constexpr float fastMetersPerSecond = 60.0f;
    const auto direction = forward * camera.Forward() + strafe * camera.Right() + lift * worldUp;
    const float speed = fast ? fastMetersPerSecond : metersPerSecond;
    camera.Position += direction * (speed * deltaSeconds / std::max(1.0f, glm::length(direction)));
}
} // namespace raylidar::viewer
