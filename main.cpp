#include "gridworld.hpp"
#include "qlearning.hpp"
#include "trainer.hpp"
#include <iostream>

int main() {
    GridWorld::Config env_cfg;
    env_cfg.width = 6;
    env_cfg.height = 6;
    env_cfg.max_steps = 200;
    env_cfg.start_x = 0;
    env_cfg.start_y = 0;
    env_cfg.goal_x = 5;
    env_cfg.goal_y = 5;

    // 障礙牆（可自行調整）
    env_cfg.walls = {
        {1,1},{1,2},{1,3},
        {3,2},{4,2}
    };

    GridWorld env(env_cfg);

    QLearningAgent::Config agent_cfg;
    agent_cfg.alpha = 0.2;
    agent_cfg.gamma = 0.99;
    agent_cfg.epsilon = 0.30;
    agent_cfg.epsilon_min = 0.02;
    agent_cfg.epsilon_decay = 0.995;

    QLearningAgent agent(env.num_states(), env.num_actions(), agent_cfg, /*seed=*/123);

    Trainer::Config tr_cfg;
    tr_cfg.episodes = 800;
    tr_cfg.max_steps_per_episode = 300;
    tr_cfg.log_every = 50;
    tr_cfg.report_last_n = 100;

    Trainer trainer(env, agent, tr_cfg);

    std::cout << "Env: " << env.name()
              << " | Agent: " << agent.name()
              << "\n";

    trainer.train();

    std::cout << "Done.\n";
    return 0;
}
