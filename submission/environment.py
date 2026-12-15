"""Implement the delivery grid using Gymnasium's Env API."""

from typing import Any

import gymnasium as gym

from rl_lab.contracts import (
    COLS,
    MAP,
    MOVES,
    REWARDS,
    ROWS,
    SLIP,
    START,
    STATE_COUNT,
    STEP_REWARD,
)


class DeliveryEnv(gym.Env[int, int]):
    """One discrete state per grid cell and four movement actions."""

    def __init__(self, slip: float = SLIP) -> None:
        """Set up the Gymnasium spaces for the delivery maze.

        Args:
            slip: Probability that a move executes in a perpendicular direction.
        """
        if not 0 <= slip <= 1:
            raise ValueError("slip must be between 0 and 1.")
        self.slip = slip
        self.observation_space = gym.spaces.Discrete(STATE_COUNT)
        self.action_space = gym.spaces.Discrete(4)  # Up, Right, Down, Left
        self._terrain = "".join(MAP)
        self._state = START

    def reset(self, *, seed: int | None = None,
              options: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        """Return (start observation, info) for a new episode.

        Args:
            seed: Gymnasium RNG seed for reproducible transitions. None keeps the current RNG.
            options: Optional reset settings from Gymnasium callers. This maze has none.
        """
        super().reset(seed=seed)
        self._state = START
        return self._state, {}

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
        """Return (next observation, reward, terminated, truncated, info).

        Args:
            action: Intended direction ID. Up=0, Right=1, Down=2, Left=3.

        The info fields describe the executed direction and the outcome.
        """
        if action not in self.action_space:
            raise ValueError(f"Invalid action {action!r}.")

        actual_action = action
        if self.slip > 0 and self.np_random.random() < self.slip:
            turn = 1 if self.np_random.random() < 0.5 else -1
            actual_action = (action + turn) % 4

        row, col = divmod(self._state, COLS)
        dr, dc = MOVES[actual_action]
        next_row, next_col = row + dr, col + dc
        if (0 <= next_row < ROWS and 0 <= next_col < COLS
                and MAP[next_row][next_col] != "#"):
            self._state = next_row * COLS + next_col

        tile = self._terrain[self._state]
        if tile == "G":
            reward = REWARDS["G"]
            terminated = True
            outcome = "goal"
        elif tile == "X":
            reward = REWARDS["X"]
            terminated = True
            outcome = "hazard"
        else:
            reward = STEP_REWARD
            terminated = False
            outcome = None

        info = {"actual_action": actual_action, "outcome": outcome}
        return self._state, reward, terminated, False, info
