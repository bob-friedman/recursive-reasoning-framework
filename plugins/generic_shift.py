"""generic_shift.py — Approved plugin (promoted from proposals/ via --approve).

Generic color-agnostic shift for ARC 25ff71a9 (LLM-derived, backtested):
demos move color-1 rows DOWN by 1 (2/2 fit via _slide color=1); test moves
color-2 column DOWN by 1 (translate(0,1,color=None) fits 3/3 demos+test).
Live DSL rejects DOWN color=2 (400 immovable) and FALL/SETTLE are no-ops,
exhaustive singles BFS finds zero wins, so a whole-grid translate op is needed.

Subclasses ArcStaticEnv, adds SHIFT action; promoted via --approve generic_shift.
"""
from typing import Any, Dict, List

from core.environment import BaseEnvironment  # noqa: F401 (contract import)
from core.grid_algebra import translate
from plugins.arc_static_env import ArcStaticEnv


class GenericShiftEnv(ArcStaticEnv):
    domain = "arc_static"
    description = "ARC static + SHIFT generic translate proposal (25ff71a9)"

    def get_valid_actions(self) -> List[str]:
        return super().get_valid_actions() + ["SHIFT"]

    def step(self, action_payload: Dict[str, Any]) -> tuple[Dict[str, Any], bool, bool]:
        action = str(action_payload.get("action", "")).upper()
        if action == "SHIFT":
            try:
                dx = int(action_payload.get("dx", 0))
                dy = int(action_payload.get("dy", 1))
            except (TypeError, ValueError):
                raise ValueError("Invalid 'dx'/'dy'; must be integers")
            self.current = translate(self.current, dx, dy, color=None)
            obs = self._obs()
            return obs, bool(obs["is_win"]), bool(obs["is_win"])
        return super().step(action_payload)
