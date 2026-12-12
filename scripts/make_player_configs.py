"""Generate both submission configurations from the official negative-half template."""

import argparse
import ast
import json
from pathlib import Path


def with_stance(template, stance):
    ranges = {
        "x": "(-0.5 * _COURT_CFG.half_length - 0.35, -0.5 * _COURT_CFG.half_length + 0.35)",
        "y": "_ROBOT_RESET_Y_RANGE",
        "yaw": "(-0.12, 0.12)",
    }
    for axis, old in ranges.items():
        original = f'"{axis}": {old},'
        if template.count(original) != 1:
            raise ValueError(f"Unexpected official template: missing unique {original}")
        template = template.replace(original, f'"{axis}": {tuple(stance[axis])},')
    return template


def with_racket_state(original, actor_source):
    model = actor_source.read_text(encoding="utf-8")
    source = next(n for n in ast.parse(model).body if isinstance(n, ast.FunctionDef) and n.name == "observed_racket_state")
    function = ast.get_source_segment(model, source)
    init = "    def __post_init__(self):\n        self.enable_corruption = False"
    addition = """    racket_state = ObsTerm(
        func=observed_racket_state,
        params={
            "asset_cfg": SceneEntityCfg("robot_0", body_names="racket_sweet_spot"),
            "shuttle_cfg": SceneEntityCfg("shuttle"),
        },
    )

"""
    if original.count(init) != 1 or original.count("@configclass\nclass ObsCfg(") != 1:
        raise ValueError("Unexpected ObsCfg in the official template")
    full = original.replace("@configclass\nclass ObsCfg(", function + "\n\n\n@configclass\nclass ObsCfg(")
    full = full.replace(init, addition + init)
    compile(full, "player_cfg.py", "exec")
    return full


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scripts = Path(__file__).resolve().parent
    stance = json.loads((scripts.parent / "configs" / "stance_1055.json").read_text(encoding="utf-8"))
    selfplay = with_stance(args.template.read_text(encoding="utf-8"), stance)
    duel = with_racket_state(selfplay, scripts / "return_curriculum_actor.py")
    for name, source in (("selfplay", selfplay), ("duel", duel)):
        path = args.output / name / "player_cfg.py"
        compile(source, str(path), "exec")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8", newline="\n")
        print(path)


if __name__ == "__main__":
    main()
