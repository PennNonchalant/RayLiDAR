#pragma once

struct GLFWwindow;

namespace raylidar::viewer
{
struct Camera;

class CameraController
{
  public:
    void Update(GLFWwindow &window, float deltaSeconds, Camera &camera);

  private:
    double m_cursorX = 0.0;
    double m_cursorY = 0.0;
    bool m_dragging = false;
};
} // namespace raylidar::viewer
