#include "qlearning.hpp"
#include <algorithm>
#include <limits>

QLearningAgent::QLearningAgent(int num_states, int num_actions, Config cfg, std::uint64_t seed)
    : nS_(num_states),
      nA_(num_actions),
      cfg_(cfg),
      rng_(seed),
      Q_(static_cast<std::size_t>(num_states) * static_cast<std::size_t>(num_actions), 0.0) {}

std::size_t QLearningAgent::idx(State s, Action a) const {
    return static_cast<std::size_t>(s) * static_cast<std::size_t>(nA_) + static_cast<std::size_t>(a);
}

double QLearningAgent::q(State s, Action a) const {
    return Q_[idx(s, a)];
}

Action QLearningAgent::argmax_action(State s) const {
    double best = -std::numeric_limits<double>::infinity();
    int best_a = 0;
    for (int a = 0; a < nA_; ++a) {
        double val = q(s, a);
        if (val > best) {
            best = val;
            best_a = a;
        }
    }
    return best_a;
}

Action QLearningAgent::act(State s) {
    if (rng_.rand01() < cfg_.epsilon) {
        return rng_.randint(0, nA_ - 1);
    }
    return argmax_action(s);
}

void QLearningAgent::update(State s, Action a, double r, State s2, bool done) {
    const double qsa = q(s, a);

    double target = r;
    if (!done) {
        double best_next = -std::numeric_limits<double>::infinity();
        for (int ap = 0; ap < nA_; ++ap) {
            best_next = std::max(best_next, q(s2, ap));
        }
        target += cfg_.gamma * best_next;
    }

    Q_[idx(s, a)] = qsa + cfg_.alpha * (target - qsa);
}

void QLearningAgent::on_episode_end() {
    cfg_.epsilon = std::max(cfg_.epsilon_min, cfg_.epsilon * cfg_.epsilon_decay);
}
