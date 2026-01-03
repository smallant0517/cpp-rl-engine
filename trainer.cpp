#include "trainer.hpp"
#include <iostream>
#include <algorithm>

Trainer::Trainer(Environment& env, QLearningAgent& agent, Config cfg)
    : env_(env), agent_(agent), cfg_(cfg) {}

void Trainer::log_progress(const std::vector<EpisodeStats>& stats) const {
    if (stats.empty()) return;

    const int n = std::min(cfg_.report_last_n, static_cast<int>(stats.size()));
    const auto begin_it = stats.end() - n;

    double avg_r = 0.0;
    double avg_steps = 0.0;
    int succ = 0;

    for (auto it = begin_it; it != stats.end(); ++it) {
        avg_r += it->total_reward;
        avg_steps += it->steps;
        succ += (it->success ? 1 : 0);
    }

    avg_r /= n;
    avg_steps /= n;
    const double succ_rate = 100.0 * static_cast<double>(succ) / n;

    const auto& last = stats.back();

    std::cout << "[ep " << last.episode << "] "
              << "avg_reward(last " << n << ")=" << avg_r
              << ", avg_steps=" << avg_steps
              << ", success_rate=" << succ_rate << "% "
              << ", epsilon=" << last.epsilon
              << "\n";
}

std::vector<EpisodeStats> Trainer::train() {
    std::vector<EpisodeStats> out;
    out.reserve(static_cast<std::size_t>(cfg_.episodes));

    for (int ep = 1; ep <= cfg_.episodes; ++ep) {
        EpisodeStats st;
        st.episode = ep;

        State s = env_.reset();
        bool done = false;

        for (int t = 0; t < cfg_.max_steps_per_episode; ++t) {
            Action a = agent_.act(s);
            StepResult sr = env_.step(a);

            agent_.update(s, a, sr.reward, sr.next_state, sr.done);

            st.total_reward += sr.reward;
            st.steps += 1;

            s = sr.next_state;
            done = sr.done;

            if (done) {
                st.success = (sr.reward > 0.0); // reaching goal adds positive reward
                break;
            }
        }

        agent_.on_episode_end();
        st.epsilon = agent_.epsilon();

        out.push_back(st);

        if (cfg_.log_every > 0 && (ep % cfg_.log_every == 0)) {
            log_progress(out);
        }
    }

    return out;
}
