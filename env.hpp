#pragma once
#include "types.hpp"
#include <string>

struct StepResult {
    State next_state;
    double reward;
    bool done;
};

class Environment {
public:
    virtual ~Environment() = default;

    virtual State reset() = 0;
    virtual StepResult step(Action a) = 0;

    virtual int num_states() const = 0;
    virtual int num_actions() const = 0;

    virtual std::string name() const = 0;
};
