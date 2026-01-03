#pragma once
#include "env.hpp"
#include <vector>
#include <string>
#include <utility>

class GridWorld : public Environment {
public:
    struct Config {
        int width = 6;
        int height = 6;
        int max_steps = 200;

        int start_x = 0;
        int start_y = 0;
        int goal_x = 5;
        int goal_y = 5;

        double step_penalty = -0.01;
        double wall_penalty = -0.05;
        double goal_reward = 1.0;

        std::vector<std::pair<int,int>> walls;
    };

    explicit GridWorld(Config cfg);

    State reset() override;
    StepResult step(Action a) override;

    int num_states() const override;
    int num_actions() const override;
    std::string name() const override { return "GridWorld"; }

    int x() const { return x_; }
    int y() const { return y_; }
    int steps() const { return steps_; }

private:
    Config cfg_;
    int x_{0}, y_{0};
    int steps_{0};

    bool in_bounds(int nx, int ny) const;
    bool is_wall(int nx, int ny) const;

    State encode(int xx, int yy) const;
};
