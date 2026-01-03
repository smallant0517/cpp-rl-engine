#pragma once
#include "types.hpp"
#include "rng.hpp"
#include <vector>
#include <string>
#include <cstddef>
#include <cstdint>

class QLearningAgent {
public:
    struct Config {
        double alpha = 0.2;
        double gamma = 0.99;
        double epsilon = 0.2;
        double epsilon_min = 0.02;
        double epsilon_decay = 0.995;
    };

    QLearningAgent(int num_states, int num_actions, Config cfg, std::uint64_t seed);

    Action act(State s);
    void update(State s, Action a, double r, State s2, bool done);
    void on_episode_end();

    double q(State s, Action a) const;
    double epsilon() const { return cfg_.epsilon; }   // 面試加分點：可觀測訓練狀態
    std::string name() const { return "Tabular Q-Learning"; }

private:
    int nS_;
    int nA_;
    Config cfg_;
    RNG rng_;
    std::vector<double> Q_; // Q[s*nA + a]

    std::size_t idx(State s, Action a) const;
    Action argmax_action(State s) const;
};
