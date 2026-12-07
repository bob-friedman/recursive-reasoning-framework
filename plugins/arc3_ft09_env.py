"""arc3_ft09_env.py — Approved plugin (promoted from proposals/ via --approve).

Minimal ARC-AGI-3 ft09 (Elementary Logic) adapter for RRF: a Lights-Out style
pattern-match puzzle. Pressing a cell toggles it plus orthogonal neighbours,
so patterns visibly overlap — the ft09 mechanic in miniature.

Tutorial scope only (levels 1-3 on a 5x5 binary grid):
- ft09_level1: target = single TOGGLE(2,2) from all-off (1-step win).
  Deliberately easy per ARC-AGI-3's tutorial-level principle.
- ft09_level2: target = TOGGLE(1,1) + TOGGLE(3,3) from all-off (2-step,
  order-independent composition; agent should backtest locally first).
- ft09_level3: target = TOGGLE(1,1) + TOGGLE(1,2) + TOGGLE(3,3) from
  all-off (3-step; adjacent presses overlap and partially cancel, so the
  agent must solve rather than guess).
- ft09_level4 (reasoning probe): classic Lights-Out direction — start is a
  fixed 8-press scramble, goal is all-off. Eyeballing fails; the agent must
  offload to Python (elimination over GF(2) or search) to compute a press
  set. Solvable by construction (re-applying the scramble clears the board).
- ft09_level5 (goal-inference probe): dynamics known from levels 1-4, but the
  target is HIDDEN — observation carries only a Hamming-distance signal, no
  target grid. The hidden goal is drawn at runtime from the 9 interior
  single-press plus-shapes (seeded per-process, never stored in source or
  logs), so replay fails and the distance signal must be used
  scientifically. Isolates exactly one new unknown. NOTE: v1 hid
  TOGGLE(3,1) in `_spec` source; the agent read the plugin file and peeked
  (see 9.9). v2 draws the press at runtime — no file anywhere contains it.

Target pattern is visible in the observation (interactive goal, not a hidden
ARC-1 answer). Wins stay legitimate via the harness predicted_outcome gate:
every live TOGGLE must state its predicted frame first — no blind spam.

Standalone BaseEnvironment promoted via --approve arc3_ft09_env.
"""
from typing import Any, Dict, List

from core.environment import BaseEnvironment  # noqa: F401 (contract import)
from core.grid_algebra import compress

SIZE = 5


def _toggle(grid, x: int, y: int):
    """Lights-Out press: flip (x,y) plus orthogonal neighbours. Returns new grid."""
    out = [row[:] for row in grid]
    for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        nx, ny = x + dx, y + dy
        if 0 <= nx < SIZE and 0 <= ny < SIZE:
            out[ny][nx] = 1 - out[ny][nx]
    return out


def _blank():
    return [[0] * SIZE for _ in range(SIZE)]


class Arc3Ft09Env(BaseEnvironment):
    domain = "arc3_logic"
    description = "ARC-AGI-3 ft09 adapter (proposal): Lights-Out pattern-match, 5x5"

    def __init__(self):
        self.task_id = ""
        self.start_grid = _blank()
        self.target = _blank()
        self.current = _blank()
        self.steps = 0
        self._blind = False

    def get_valid_actions(self) -> List[str]:
        return ["TOGGLE", "RESET"]

    def _spec(self, task_id: str):
        base = _blank()
        if task_id == "ft09_level1":
            return base, _toggle(base, 2, 2)
        if task_id == "ft09_level2":
            return base, _toggle(_toggle(base, 1, 1), 3, 3)
        if task_id == "ft09_level3":
            return base, _toggle(_toggle(_toggle(base, 1, 1), 1, 2), 3, 3)
        if task_id == "ft09_level4":
            start = base
            for x, y in ((0, 0), (0, 4), (1, 2), (2, 0),
                         (2, 4), (3, 3), (4, 1), (4, 4)):
                start = _toggle(start, x, y)
            return start, _blank()
        if task_id == "ft09_level5":
            import random
            _rng = random.Random(int.from_bytes(__import__("os").urandom(8), "big"))
            x = _rng.randint(1, 3)
            y = _rng.randint(1, 3)
            return base, _toggle(base, x, y)
        raise ValueError(
            f"Unknown ft09 task '{task_id}'. Known: ft09_level1, ft09_level2, ft09_level3, ft09_level4, ft09_level5")

    def start(self, task_id: str) -> Dict[str, Any]:
        self.task_id = task_id
        self.start_grid, self.target = self._spec(task_id)
        self._blind = (task_id == "ft09_level5")
        if self.target == self.start_grid:
            raise ValueError(f"{task_id}: target must differ from start")
        self.current = [row[:] for row in self.start_grid]
        self.steps = 0
        return self._obs()

    def step(self, action_payload: Dict[str, Any]) -> tuple[Dict[str, Any], bool, bool]:
        err = self.validate_action(action_payload)
        if err:
            raise ValueError(err)
        action = str(action_payload.get("action", "")).upper()
        if action == "RESET":
            self.current = [row[:] for row in self.start_grid]
        elif action == "TOGGLE":
            try:
                x = int(action_payload["x"])
                y = int(action_payload["y"])
            except (KeyError, TypeError, ValueError):
                raise ValueError("TOGGLE needs integer 'x' and 'y'")
            if not (0 <= x < SIZE and 0 <= y < SIZE):
                raise ValueError(f"TOGGLE (x,y) out of range 0..{SIZE - 1}")
            self.current = _toggle(self.current, x, y)
        self.steps += 1
        obs = self._obs()
        return obs, bool(obs["is_win"]), bool(obs["is_win"])

    def _obs(self) -> Dict[str, Any]:
        win = self.current == self.target
        obs = {"task_id": self.task_id, "current_grid": self.current,
               "algebra": compress(self.current),
               "steps": self.steps, "is_win": win}
        if self._blind:
            obs["distance"] = sum(1 for r1, r2 in zip(self.current, self.target)
                                  for a, b in zip(r1, r2) if a != b)
        else:
            obs["target_grid"] = self.target
        return obs

    def get_observation_schema(self) -> Dict[str, Any]:
        return {"type": "object",
                "properties": {"task_id": {"type": "string"},
                               "current_grid": {"type": "array"},
                               "target_grid": {"type": "array"},
                               "steps": {"type": "integer"},
                               "is_win": {"type": "boolean"}}}
