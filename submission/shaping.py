"""Choose parameters for the six two-goal reward-shaping scenarios."""

from rl_lab.shaping import Parameters


def near_risky() -> Parameters:
    """Choose the near goal by the cliff-edge route."""
    return Parameters(slip=0, gamma=0.5, step_reward=-1)

def near_safe() -> Parameters:
    """Choose the near goal by the upper route."""
    return Parameters(slip=0.3, gamma=0.5, step_reward=-1)


def far_risky() -> Parameters:
    """Choose the far goal by the cliff-edge route."""
    return Parameters(slip=0, gamma=0.99, step_reward=-1)


def far_safe() -> Parameters:
    """Choose the far goal by the upper route."""
    return Parameters(slip=0.3, gamma=0.99, step_reward=-1)


def avoid_all_exits() -> Parameters:
    """Stay in a cycle without entering a terminal cell."""
    return Parameters(slip=0, gamma=0.99, step_reward=1)


def rush_to_exit() -> Parameters:
    """Step into the nearest terminal cell immediately."""
    return Parameters(slip=0, gamma=0.1, step_reward=-10)
