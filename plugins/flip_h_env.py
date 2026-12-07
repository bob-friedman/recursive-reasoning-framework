"""flip_h_env.py — Approved plugin (promoted from proposals/ via --approve).

Whole-grid horizontal mirror for ARC 67a3c6ac (LLM-derived, backtested):
demos+test all satisfy output == [row[::-1] for row in input] (3/3 fit:
demo0 4x4, demo1 7x7, test 3x3->3x3). Live DSL MIRROR/REFLECT only act on
color-1 cells (reflect_object/symmetry_complete color=1) and exhaustive
singles + depth-2/3 BFS over default payloads finds zero wins, so a
whole-grid flip op is needed.

Subclasses ArcStaticEnv, adds one FLIP action; promoted via --approve flip_h_env.
"""
from typing import Any, Dict, List

from core.environment import BaseEnvironment  # noqa: F401 (contract import)
from plugins.arc_static_env import ArcStaticEnv


def flip_h(grid):
    """Whole-grid left-right mirror. Returns new grid."""
    return [row[::-1] for row in grid]


class FlipHEnv(ArcStaticEnv):
    domain = "arc_static"
    description = "ARC static + FLIP whole-grid horizontal-mirror proposal (67a3c6ac)"

    def get_valid_actions(self) -> List[str]:
        return super().get_valid_actions() + ["FLIP"]

    def step(self, action_payload: Dict[str, Any]) -> tuple[Dict[str, Any], bool, bool]:
        action = str(action_payload.get("action", "")).upper()
        if action == "FLIP":
            self.current = flip_h(self.current)
            obs = self._obs()
            return obs, bool(obs["is_win"]), bool(obs["is_win"])
        return super().step(action_payload)
