"""arc_subst_env.py — Approved plugin (promoted from proposals/ via --approve).

Fractal substitution op for ARC 007bbfb7 (LLM-derived, backtested in
logs/007bbfb7_agent.log and banked as skills:fractal_kronecker_check):
each cell expands to an h×w block — background(0) becomes a blank block,
any nonzero cell becomes a full copy of the input grid.

Subclasses ArcStaticEnv, adds one SUBST action; promoted via --approve arc_subst_env.
"""
from typing import Any, Dict, List

from core.environment import BaseEnvironment  # noqa: F401 (contract import)
from plugins.arc_static_env import ArcStaticEnv


def substitute_expand(grid, background=0):
    """Kronecker-style self-substitution. Returns the expanded grid.

    Raises ValueError if the (h*h)×(w*w) result would exceed 30×30.
    """
    h = len(grid)
    w = len(grid[0])
    out_h, out_w = h * h, w * w
    if out_h > 30 or out_w > 30:
        raise ValueError(f"substitution {h}x{w} -> {out_h}x{out_w} exceeds 30x30")
    blank = [[background] * w for _ in range(h)]
    out = [[background] * out_w for _ in range(out_h)]
    for by in range(h):
        for bx in range(w):
            blk = grid if grid[by][bx] != background else blank
            for dy in range(h):
                for dx in range(w):
                    out[by * h + dy][bx * w + dx] = blk[dy][dx]
    return out


class ArcSubstEnv(ArcStaticEnv):
    domain = "arc_static"
    description = "ARC static + SUBST fractal-substitution proposal (007bbfb7)"

    def get_valid_actions(self) -> List[str]:
        return super().get_valid_actions() + ["SUBST"]

    def step(self, action_payload: Dict[str, Any]) -> tuple[Dict[str, Any], bool, bool]:
        action = str(action_payload.get("action", "")).upper()
        if action == "SUBST":
            self.current = substitute_expand(self.current)
            obs = self._obs()
            return obs, bool(obs["is_win"]), bool(obs["is_win"])
        return super().step(action_payload)
