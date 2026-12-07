"""arc_static_env.py — ARC-1 style static I/O adapter (no new physics).

Each task shows demo input/output pairs plus a test input. The agent transforms
current_grid (starting = test input) with the SAME action set as arc_grid_env.
Win when current_grid exactly equals the expected output (exact-match verifier).

Tasks (rule families already admitted):
- arc1_fill_1:    fill enclosed interior (flood_fill_interior)
- arc1_recolor_1: recolor smallest object to 3
- arc1_move_1:    slide block RIGHT until wall-adjacent

Ground truth = the admitted op applied to the input. Demos vary size/position.
"""
from typing import Any, Dict, List
from core.environment import BaseEnvironment
from core.grid_algebra import (align_tops, beat_mark, center_object, compress,
    cover_color, crop_to_bbox, downscale_integer, erase_by_size, fall_rigid,
    find_objects, flood_fill_interior, frame_merged_bbox, hollow_object,
    mirror_repeat, recolor_by_rank, reflect_object, repeat_until_wall,
    rotate_object, settle_sand, smallest, sort_row_by_area, stamp_copy,
    swap_colors, symmetry_complete, tile_pattern, topk_keep, upscale_integer)
from plugins.arc_grid_env import ArcGridEnv as _GridEnv

MOVABLE = (1, 4)


class ArcStaticEnv(BaseEnvironment):
    domain = "arc_static"
    description = "ARC-1 static I/O adapter: demo pairs + test input, exact-match win"

    def __init__(self):
        self.task_id = ""
        self.input_grid = []
        self.current = []
        self.expected = []
        self.demos = []
        self._tmp = _GridEnv()

    def get_valid_actions(self) -> List[str]:
        return ["LEFT", "RIGHT", "UP", "DOWN", "ROTATE", "REFLECT", "MIRROR", "TILE",
                "HOLLOW", "COVER", "RANK", "REPEAT", "MREPEAT", "UPSCALE", "DOWNSCALE",
                "CROP", "CENTER", "FALL", "ALIGN", "SETTLE", "SWAP", "TRIM", "FRAME",
                "SORTX", "TOPK", "BEAT", "STAMP", "FILL", "RECOLOR", "RESET"]

    # --- custom samples: samples/<task_id>.json (paste-and-run, no code) ---
    # Two forms (both explorable; the test answer is never exposed live, only is_win):
    #   1. {"rule": "<name>"|[ "<name>", ... ] (ordered sequence, 2+ steps),
    #       "demos": [{"input": G, "output": G?}...], "test": {"input": G, "output": G?}}.
    #      Outputs optional: omitted outputs are derived from the named rule(s).
    #   2. No "rule" at all: {"demos": [{"input": G, "output": G}...],
    #      "test": {"input": G, "output": G}}. All outputs required and used
    #      directly as ground truth. This is the exploration form: any real ARC
    #      task (including 4+ unknown chains) runs with zero pre-spec.
    _RULES = ("fill", "recolor", "move", "hollow", "cover", "mirror",
              "tile", "swap", "repeat", "mrepeat", "crop", "center",
              "rank", "rotate", "reflect", "fall", "upscale",
              "downscale", "align", "settle", "sortx", "topk",
              "beat", "trim", "frame", "stamp", "count", "rot4")

    def _load_custom(self, task_id: str):
        """Returns (rule_or_None, demo_ins, test_in, expected) where expected is
        {"demos": [grids], "test": grid}. Rule absent => exploration form."""
        import json
        from pathlib import Path
        p = Path(__file__).resolve().parent.parent / "samples" / f"{task_id}.json"
        if not p.exists():
            return None
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            raise ValueError(f"Cannot read samples/{task_id}.json: {e}")
        raw = doc.get("rule", None)
        if raw is None:
            rule = None
        else:
            rule = [r.lower() for r in raw] if isinstance(raw, list) else str(raw).lower()
            if isinstance(rule, list):
                ok = len(rule) >= 2 and all(r in self._RULES for r in rule)
            else:
                ok = rule in self._RULES
            if not ok:
                raise ValueError(f"samples/{task_id}.json: rule must be a name or sequence of 2+ names from {self._RULES}")
        demos = doc.get("demos", [])
        if not isinstance(demos, list) or not demos:
            raise ValueError(f"samples/{task_id}.json: need >=1 demo with input")
        demo_ins, demo_outs = [], []
        for i, d in enumerate(demos):
            if not isinstance(d, dict) or "input" not in d:
                raise ValueError(f"samples/{task_id}.json: demo {i} needs 'input'")
            gi = self._coerce_grid(d["input"], f"demo {i} input")
            demo_ins.append(gi)
            if "output" in d:  # verify supplied output matches the rule (else reject)
                go = self._coerce_grid(d["output"], f"demo {i} output")
                if rule is not None and self._rule_apply(rule, gi) != go:
                    raise ValueError(
                        f"samples/{task_id}.json: demo {i} output contradicts rule '{rule}'")
                demo_outs.append(go)
            elif rule is not None:
                demo_outs.append(self._rule_apply(rule, gi))
            else:
                raise ValueError(f"samples/{task_id}.json: demo {i} needs 'output' without a rule")
        test = doc.get("test", {})
        if not isinstance(test, dict) or "input" not in test:
            raise ValueError(f"samples/{task_id}.json: need test.input")
        test_in = self._coerce_grid(test["input"], "test input")
        if "output" in test:
            test_out = self._coerce_grid(test["output"], "test output")
            if rule is not None and self._rule_apply(rule, test_in) != test_out:
                raise ValueError(
                    f"samples/{task_id}.json: test output contradicts rule '{rule}'")
        elif rule is not None:
            test_out = self._rule_apply(rule, test_in)
        else:
            raise ValueError(f"samples/{task_id}.json: need test.output without a rule")
        return rule, demo_ins, test_in, {"demos": demo_outs, "test": test_out}

    @staticmethod
    def _coerce_grid(g, what: str):
        if (not isinstance(g, list) or not g or
                not all(isinstance(r, list) and r for r in g)):
            raise ValueError(f"invalid grid for {what}: need non-empty rows")
        w = len(g[0])
        if any(len(r) != w for r in g):
            raise ValueError(f"invalid grid for {what}: ragged rows")
        if any(not isinstance(v, int) or v < 0 or v > 9 for r in g for v in r):
            raise ValueError(f"invalid grid for {what}: values must be ints 0-9")
        if len(g) > 30 or w > 30:
            raise ValueError(f"invalid grid for {what}: max 30x30")
        return [[int(v) for v in r] for r in g]

    def _spec(self, task_id: str):
        custom = self._load_custom(task_id)
        if custom is not None:
            return custom
        rule, demo_ins, test_in = self._spec_builtin(task_id)
        return (rule, demo_ins, test_in,
                {"demos": [self._rule_apply(rule, d) for d in demo_ins],
                 "test": self._rule_apply(rule, test_in)})

    def _spec_builtin(self, task_id: str):
        if task_id == "arc1_fill_1":
            d1 = [
                [0, 0, 0, 0, 0],
                [0, 2, 2, 2, 0],
                [0, 2, 0, 2, 0],
                [0, 2, 2, 2, 0],
                [0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0],
                [0, 0, 2, 2, 2, 0],
                [0, 0, 2, 0, 2, 0],
                [0, 0, 2, 0, 2, 0],
                [0, 0, 2, 2, 2, 0],
                [0, 0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0, 0],
                [0, 2, 2, 2, 2, 2, 0],
                [0, 2, 0, 0, 0, 2, 0],
                [0, 2, 0, 0, 0, 2, 0],
                [0, 2, 0, 0, 0, 2, 0],
                [0, 2, 2, 2, 2, 2, 0],
                [0, 0, 0, 0, 0, 0, 0],
            ]
            return "fill", [d1, d2], test
        if task_id == "arc1_recolor_1":
            d1 = [
                [0, 0, 0, 0, 0],
                [0, 1, 1, 0, 0],
                [0, 1, 1, 0, 0],
                [0, 0, 0, 1, 2],
                [0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [0, 1, 1, 0, 0, 2],
                [0, 1, 1, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0],
                [0, 1, 1, 0, 2],
                [0, 1, 1, 0, 0],
                [0, 0, 0, 0, 0],
            ]
            return "recolor", [d1, d2], test
        if task_id == "arc1_move_1":
            d1 = [
                [0, 0, 0, 0, 2],
                [0, 1, 1, 0, 2],
                [0, 1, 1, 0, 2],
                [0, 0, 0, 0, 2],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 2],
                [0, 0, 1, 0, 0, 2],
                [0, 0, 1, 0, 0, 2],
                [0, 0, 0, 0, 0, 2],
            ]
            test = [
                [0, 0, 0, 0, 2],
                [0, 1, 1, 0, 2],
                [0, 1, 1, 0, 2],
                [0, 0, 0, 0, 2],
            ]
            return "move", [d1, d2], test
        if task_id == "arc1_hollow_1":
            d1 = [
                [0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0],
                [0, 1, 1, 1, 0],
                [0, 1, 1, 1, 0],
                [0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 1, 0],
                [0, 1, 1, 1, 1, 0],
                [0, 1, 1, 1, 1, 0],
                [0, 1, 1, 1, 1, 0],
                [0, 0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 1, 1, 0],
                [0, 1, 1, 1, 1, 1, 0],
                [0, 1, 1, 1, 1, 1, 0],
                [0, 1, 1, 1, 1, 1, 0],
                [0, 1, 1, 1, 1, 1, 0],
                [0, 0, 0, 0, 0, 0, 0],
            ]
            return "hollow", [d1, d2], test
        if task_id == "arc1_cover_1":
            d1 = [
                [0, 0, 0, 0, 0],
                [0, 1, 1, 0, 0],
                [0, 1, 1, 0, 4],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 1, 0],
                [0, 0, 0, 1, 0, 0],
                [0, 4, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0, 0, 0],
                [0, 1, 0, 0, 0, 4, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
            ]
            return "cover", [d1, d2], test
        if task_id == "arc1_mirror_1":
            d1 = [
                [0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [0, 1, 0, 1, 0],
                [0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 1, 0, 1, 0],
                [0, 0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0],
                [0, 1, 0, 1, 0, 0],
                [0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]
            return "mirror", [d1, d2], test
        if task_id == "arc1_tile_1":
            d1 = [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 0, 1, 0, 0, 1, 0, 0, 0, 2],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 2],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 2],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ]
            return "tile", [d1, d2], test
        if task_id == "arc1_swap_1":
            d1 = [
                [0, 0, 0, 0, 0],
                [0, 1, 1, 0, 0],
                [0, 0, 0, 4, 0],
                [0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0],
                [0, 0, 4, 4, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0],
                [0, 4, 0, 1, 0],
                [0, 4, 0, 1, 0],
                [0, 0, 0, 0, 0],
            ]
            return "swap", [d1, d2], test
        if task_id == "arc1_repeat_1":
            d1 = [
                [0, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 2],
                [0, 0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 2],
                [0, 0, 0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 2],
                [0, 0, 0, 0, 0, 0, 0, 0],
            ]
            return "repeat", [d1, d2], test
        if task_id == "arc1_mrepeat_1":
            d1 = [
                [0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 0, 1, 0, 0, 0, 0, 2],
                [0, 0, 0, 0, 0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0, 0, 0],
                [1, 0, 1, 1, 0, 0, 0, 2],
                [0, 0, 0, 0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 1, 1, 0, 0, 0, 0, 2],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ]
            return "mrepeat", [d1, d2], test
        if task_id == "arc1_crop_1":
            d1 = [
                [0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 0, 0],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0],
                [0, 0, 4, 0, 0],
                [0, 0, 4, 4, 0],
                [0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 4, 0, 0],
                [0, 0, 0, 4, 4, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
            ]
            return "crop", [d1, d2], test
        if task_id == "arc1_center_1":
            d1 = [
                [1, 1, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 1],
                [0, 0, 0, 1, 1],
                [0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 0],
            ]
            return "center", [d1, d2], test
        if task_id == "arc1_rank_1":
            d1 = [
                [0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 1, 0],
                [0, 0, 0, 0, 1, 0],
                [0, 1, 1, 0, 0, 0],
                [0, 1, 1, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0],
                [0, 1, 0, 4, 0],
                [0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0],
                [0, 1, 1, 1, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 4, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 1, 1, 0],
                [0, 1, 0, 0, 1, 1, 0],
            ]
            return "rank", [d1, d2], test
        if task_id == "arc1_rotate_1":
            d1 = [
                [0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [0, 1, 1, 1, 0],
                [0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
                [0, 1, 1, 1, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0],
                [0, 0, 1, 1, 0],
                [0, 1, 1, 0, 0],
                [0, 0, 0, 0, 0],
            ]
            return "rotate", [d1, d2], test
        if task_id == "arc1_reflect_1":
            d1 = [
                [0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 1, 1, 1, 0],
                [0, 0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0],
                [0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 1, 0],
                [0, 0, 1, 1, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]
            return "reflect", [d1, d2], test
        if task_id == "arc1_fall_1":
            d1 = [
                [0, 0, 0, 0, 0],
                [0, 1, 1, 0, 0],
                [0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [2, 2, 2, 2, 2],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 1, 1, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [2, 2, 2, 2, 2, 2],
            ]
            test = [
                [0, 0, 0, 0, 0],
                [0, 0, 1, 1, 0],
                [0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [2, 2, 2, 2, 2],
            ]
            return "fall", [d1, d2], test
        if task_id == "arc1_upscale_1":
            d1 = [
                [0, 0, 0, 0, 0],
                [0, 1, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 1, 0, 1, 0],
                [0, 0, 0, 0, 0],
            ]
            d2 = [
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0],
                [0, 1, 1, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 0],
            ]
            return "upscale", [d1, d2], test
        if task_id == "arc1_downscale_1":
            d1 = [
                [1, 1, 0, 0, 2, 2],
                [1, 1, 0, 0, 2, 2],
                [0, 0, 4, 4, 0, 0],
                [0, 0, 4, 4, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]
            d2 = [
                [1, 1, 4, 4],
                [1, 1, 4, 4],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ]
            test = [
                [0, 0, 2, 2, 0, 0],
                [0, 0, 2, 2, 0, 0],
                [4, 4, 0, 0, 1, 1],
                [4, 4, 0, 0, 1, 1],
                [0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]
            return "downscale", [d1, d2], test
        if task_id == "arc1_align_1":
            d1 = [
                [0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 4, 0, 0],
                [0, 0, 0, 0, 4, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0],
                [0, 1, 0, 4, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 1, 0],
                [0, 4, 0, 0, 0, 0],
                [0, 4, 4, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]
            return "align", [d1, d2], test
        if task_id == "arc1_settle_1":
            d1 = [
                [0, 1, 0, 4, 0],
                [1, 0, 0, 0, 0],
                [0, 0, 1, 0, 4],
                [0, 0, 0, 0, 0],
                [2, 2, 2, 2, 2],
            ]
            d2 = [
                [0, 0, 1, 0, 0, 0],
                [1, 0, 0, 4, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [2, 2, 2, 2, 2, 2],
            ]
            test = [
                [0, 0, 0, 1, 0, 0],
                [0, 4, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0],
                [2, 2, 2, 2, 2, 2],
            ]
            return "settle", [d1, d2], test
        if task_id == "arc1_sortx_1":
            d1 = [
                [0, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 4, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0],
                [0, 0, 4, 4, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 4, 4, 4, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0],
            ]
            return "sortx", [d1, d2], test
        if task_id == "arc1_topk_1":
            d1 = [
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 4, 0, 0],
                [0, 0, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 4, 4, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 1, 0, 0, 0],
                [0, 0, 4, 4, 4, 4, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 1, 1, 0, 0],
            ]
            return "topk", [d1, d2], test
        if task_id == "arc1_beat_1":
            d1 = [
                [0, 0, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 1, 2],
                [0, 0, 0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0],
                [0, 1, 1, 0, 0, 0, 0],
                [1, 0, 1, 0, 0, 2, 0],
                [0, 0, 0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 1, 0, 0, 0],
                [1, 0, 1, 0, 0, 0, 0, 2],
                [0, 0, 0, 0, 0, 0, 0, 0],
            ]
            return "beat", [d1, d2], test
        if task_id == "arc1_trim_1":
            d1 = [
                [0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
                [0, 0, 0, 1, 1, 0],
                [0, 1, 1, 0, 0, 0],
                [0, 1, 1, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0],
                [0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 4, 0],
                [0, 0, 0, 1, 1, 0, 0],
                [0, 1, 1, 0, 0, 0, 0],
                [0, 1, 1, 0, 0, 0, 0],
            ]
            return "trim", [d1, d2], test
        if task_id == "arc1_frame_1":
            d1 = [
                [0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
            ]
            return "frame", [d1, d2], test
        if task_id == "arc1_stamp_1":
            d1 = [
                [0, 0, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0, 0, 0],
            ]
            return "stamp", [d1, d2], test
        if task_id == "arc1_count_1":
            d1 = [
                [0, 0, 0, 0, 0, 0, 1],
                [1, 1, 4, 4, 4, 4, 4],
                [0, 0, 0, 0, 0, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0, 0],
                [0, 1, 4, 4, 4, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 4, 4, 4, 4, 0, 0],
                [0, 1, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 0],
            ]
            return "count", [d1, d2], test
        if task_id == "arc1_rot4_1":
            d1 = [
                [4, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
                [1, 1, 1, 1, 1],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
            ]
            d2 = [
                [0, 0, 0, 0, 0, 0],
                [0, 4, 0, 1, 0, 0],
                [0, 0, 0, 1, 0, 0],
                [0, 1, 1, 1, 1, 0],
                [0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]
            test = [
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 1, 0, 0],
                [0, 0, 0, 1, 0, 0, 0],
                [0, 0, 1, 1, 1, 0, 4],
                [0, 0, 0, 0, 0, 0, 0],
            ]
            return "rot4", [d1, d2], test
        raise ValueError(f"Unknown static task '{task_id}'")

    def _rule_apply(self, rule, grid):
        if isinstance(rule, list):  # ordered composition, applied left to right
            for r in rule:
                grid = self._rule_apply(r, grid)
            return grid
        if rule == "fill":
            out, _ = flood_fill_interior(grid, color=1)
            return out
        if rule == "recolor":
            return self._recolor_smallest(grid)
        if rule == "move":
            g = [row[:] for row in grid]
            for _ in range(20):  # slide RIGHT to wall (bounded)
                nxt = self._tmp._slide(g, "RIGHT", color=1)
                if nxt == g:
                    break
                g = nxt
            return g
        if rule == "hollow":
            out, _ = hollow_object(grid, color=1)
            return out
        if rule == "cover":
            out, _ = cover_color(grid, color=1)
            return out
        if rule == "mirror":
            out, _ = symmetry_complete(grid, axis="vertical", color=1)
            return out
        if rule == "tile":
            out, _ = tile_pattern(grid, color=1)
            return out
        if rule == "swap":
            return swap_colors(grid, color_a=1, color_b=4)
        if rule == "repeat":
            out, _ = repeat_until_wall(grid, color=1)
            return out
        if rule == "mrepeat":
            out, _ = mirror_repeat(grid, color=1)
            return out
        if rule == "crop":
            out, _ = crop_to_bbox(grid)
            return out
        if rule == "center":
            out, _ = center_object(grid, color=1)
            return out
        if rule == "rank":
            out, _ = recolor_by_rank(grid, rank=1)
            return out
        if rule == "rotate":
            out, _ = rotate_object(grid, color=1)
            return out
        if rule == "reflect":
            out, _ = reflect_object(grid, color=1)
            return out
        if rule == "fall":
            out, _ = fall_rigid(grid, color=1)
            return out
        if rule == "upscale":
            out = upscale_integer(grid)
            if out is None:
                raise ValueError("upscale exceeds bounds")
            return out
        if rule == "downscale":
            out = downscale_integer(grid)
            if out is None:
                raise ValueError("downscale needs even dims")
            return out
        if rule == "align":
            out, _ = align_tops(grid)
            return out
        if rule == "settle":
            out, _ = settle_sand(grid)
            return out
        if rule == "sortx":
            out, _ = sort_row_by_area(grid)
            return out
        if rule == "topk":
            out, _ = topk_keep(grid, k=2)
            return out
        if rule == "beat":
            out, _ = beat_mark(grid, color=1)
            return out
        if rule == "trim":
            out, _ = erase_by_size(grid, min_area=2, max_area=3)
            return out
        if rule == "frame":
            out, _ = frame_merged_bbox(grid)
            return out
        if rule == "stamp":
            out, _ = stamp_copy(grid, dx=3, dy=0, color=1)
            return out
        if rule == "count":
            out, _ = cover_color(grid, color=4)
            return out
        if rule == "rot4":
            out, _ = cover_color(grid, color=4)
            return out
        raise ValueError(rule)

    def _recolor_smallest(self, grid, to_color=3):
        objs = [o for o in find_objects(grid) if o["color"] not in (0, 2)]
        if not objs:
            return [row[:] for row in grid]
        tgt = smallest(objs)
        out = [row[:] for row in grid]
        for x, y in tgt["cells"]:
            out[y][x] = to_color
        return out

    def start(self, task_id: str) -> Dict[str, Any]:
        self.task_id = task_id
        rule, demo_ins, test_in, expected = self._spec(task_id)
        self.demos = [{"input": d, "output": o}
                      for d, o in zip(demo_ins, expected["demos"])]
        self.input_grid = [row[:] for row in test_in]
        self.expected = [row[:] for row in expected["test"]]
        assert self.expected != self.input_grid, f"{task_id}: test must require action"
        self.current = [row[:] for row in self.input_grid]
        return self._obs()

    def step(self, action_payload: Dict[str, Any]) -> tuple[Dict[str, Any], bool, bool]:
        err = self.validate_action(action_payload)
        if err:
            raise ValueError(err)
        action = str(action_payload.get("action", "")).upper()
        if action == "RESET":
            self.current = [row[:] for row in self.input_grid]
        elif action in ("LEFT", "RIGHT", "UP", "DOWN"):
            try:
                color = int(action_payload.get("color", 1))
            except (TypeError, ValueError):
                raise ValueError("Invalid 'color'; must be integer")
            if color not in MOVABLE:
                raise ValueError(f"Color {color} immovable. Movable: {list(MOVABLE)}")
            self.current = self._tmp._slide(self.current, action, color=color)
        elif action == "RECOLOR":
            self.current = self._recolor_smallest(self.current, 3)
        elif action == "MIRROR":
            from core.grid_algebra import symmetry_complete
            axis = str(action_payload.get("axis", "vertical")).lower()
            if axis not in ("vertical", "horizontal"):
                raise ValueError("Invalid 'axis'")
            self.current, _ = symmetry_complete(self.current, axis=axis, color=1)
        elif action in ("HOLLOW", "COVER", "RANK", "REPEAT", "MREPEAT", "UPSCALE",
                        "DOWNSCALE", "CROP", "CENTER", "FALL", "ALIGN", "SETTLE", "SWAP",
                        "TRIM", "FRAME", "SORTX", "TOPK", "BEAT", "STAMP", "ROTATE",
                        "REFLECT", "TILE", "FILL"):
            # delegate every DSL action through the grid env's generic dispatcher
            if action == "ROTATE":
                from core.grid_algebra import rotate_object
                self.current, _ = rotate_object(self.current, color=1)
            elif action == "REFLECT":
                from core.grid_algebra import reflect_object
                self.current, _ = reflect_object(self.current, color=1)
            elif action == "TILE":
                from core.grid_algebra import tile_pattern
                self.current, _ = tile_pattern(self.current, color=1)
            elif action == "FILL":
                self.current, _ = flood_fill_interior(self.current, color=1)
            else:
                self.current = self._tmp._batch_action(self.current, action, dict(
                    {k: v for k, v in action_payload.items() if k != "action"}))
        obs = self._obs()
        return obs, bool(obs["is_win"]), bool(obs["is_win"])

    def _obs(self):
        win = self.current == self.expected
        return {"task_id": self.task_id, "input_grid": self.input_grid,
                "current_grid": self.current,
                "demo_pairs": self.demos,
                "algebra": compress(self.current), "is_win": win}
