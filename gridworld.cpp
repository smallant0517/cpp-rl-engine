#include "gridworld.hpp"
#include <algorithm>

GridWorld::GridWorld(Config cfg) : cfg_(std::move(cfg)) {
    cfg_.goal_x  = std::clamp(cfg_.goal_x,  0, cfg_.width  - 1);
    cfg_.goal_y  = std::clamp(cfg_.goal_y,  0, cfg_.height - 1);
    cfg_.start_x = std::clamp(cfg_.start_x, 0, cfg_.width  - 1);
    cfg_.start_y = std::clamp(cfg_.start_y, 0, cfg_.height - 1);
}

State GridWorld::encode(int xx, int yy) const {
    return yy * cfg_.width + xx;
}

bool GridWorld::in_bounds(int nx, int ny) const {
    return (0 <= nx && nx < cfg_.width && 0 <= ny && ny < cfg_.height);
}

bool GridWorld::is_wall(int nx, int ny) const {
    for (const auto& w : cfg_.walls) {
        if (w.first == nx && w.second == ny) return true;
    }
    return false;
}

State GridWorld::reset() {
    x_ = cfg_.start_x;
    y_ = cfg_.start_y;
    steps_ = 0;
    return encode(x_, y_);
}

StepResult GridWorld::step(Action a) {
    // 0=Up,1=Right,2=Down,3=Left
    int nx = x_;
    int ny = y_;

    if (a == 0) ny -= 1;
    else if (a == 1) nx += 1;
    else if (a == 2) ny += 1;
    else if (a == 3) nx -= 1;

    steps_++;

    double r = cfg_.step_penalty;

    if (!in_bounds(nx, ny) || is_wall(nx, ny)) {
        nx = x_;
        ny = y_;
        r += cfg_.wall_penalty;
    }

    x_ = nx;
    y_ = ny;

    bool done = false;
    if (x_ == cfg_.goal_x && y_ == cfg_.goal_y) {
        r += cfg_.goal_reward;
        done = true;
    }
    if (steps_ >= cfg_.max_steps) {
        done = true;
    }

    return StepResult{ encode(x_, y_), r, done };
}

int GridWorld::num_states() const {
    return cfg_.width * cfg_.height;
}

int GridWorld::num_actions() const {
    return 4;
}
