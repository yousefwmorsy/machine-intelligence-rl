"""Implement Bellman action values, a synchronous sweep, and value iteration."""

from collections.abc import Sequence

from rl_lab.model import FiniteModel


def action_values(model: FiniteModel, values: Sequence[float], state: int, gamma: float) -> tuple[float, ...]:
    """Return one expected return per action in model.actions order.

    Args:
        model: Supplied transition model with states, actions, and outcome branches.
        values: Current estimates of V(s), indexed by state ID.
        state: ID of the state whose actions are being evaluated.
        gamma: Discount factor for future rewards.
    """
    Q = []
    for action in model.actions:
        q_value = 0
        if not model.is_terminal(state):
            for probability, next_state, reward, terminated in model.transitions(state, action):
                if terminated:
                    q_value += probability * reward
                else:
                    q_value += probability * (reward + gamma * values[next_state])
        Q.append(q_value)
    return tuple(Q)


def value_iteration_sweep(model: FiniteModel, values: Sequence[float], gamma: float
                          ) -> tuple[list[float], list[int | None], float]:
    """Return (new_values, policy, max_delta) for one synchronous sweep.

    Args:
        model: Supplied transition model defining the states and action IDs.
        values: Read-only estimates from the previous sweep, indexed by state ID.
        gamma: Discount factor for future rewards.

    The new values and policy are indexed by state ID. max_delta measures
    the largest absolute change from the supplied values.
    """
    new_values = []
    policy = []
    max_delta = 0.0

    for state in model.states:
        q_values = action_values(model, values, state, gamma)
        best_action_value = max(q_values)
        best_action_index = q_values.index(best_action_value)

        if model.is_terminal(state):
            best_action_index = None

        new_values.append(best_action_value)
        policy.append(best_action_index)

        delta = abs(best_action_value - values[state])
        max_delta = max(max_delta, delta)

    return new_values, policy, max_delta



def value_iteration(model: FiniteModel, *, gamma: float, max_iterations: int = 200,
                    tolerance: float = 1e-6) -> tuple[list[float], list[int | None], int]:
    """Return (values, policy, completed_sweeps) for a planning run.

    Args:
        model: Supplied transition model to plan on.
        gamma: Discount factor for future rewards.
        max_iterations: Maximum number of sweeps, including zero for the initial result.
        tolerance: Largest value change that counts as convergence.
    """
    values = [0] * len(model.states)
    policy = [None] * len(model.states)
    completed_sweeps = 0

    for _ in range(max_iterations):
        new_values, new_policy, max_delta = value_iteration_sweep(model, values, gamma)
        values = new_values
        policy = new_policy
        completed_sweeps += 1

        if max_delta < tolerance:
            break

    return values, policy, completed_sweeps
