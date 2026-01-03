#pragma once
#include "env.hpp"
#include "qlearning.hpp"
#include <vector>
#include <cstdint>

struct EpisodeStats {
    int episode = 0;
    int steps = 0;
    double total_reward = 0.0;
    double epsilon = 0.0;
    bool success = false;
};

class Trainer {
public:
    struct Config {
        int episodes = 800;
        int max_steps_per_episode = 300;
        int log_every = 50;
        std::uint64_t seed = 42;
        int report_last_n = 100;
    };

    Trainer(Environment& env, QLearningAgent& agent, Config cfg);

    std::vector<EpisodeStats> train();

private:
    Environment& env_;
    QLearningAgent& agent_;
    Config cfg_;

    void log_progress(const std::vector<EpisodeStats>& stats) const;
};
