"""Named, reproducible run configurations. Paths in a TOML file are relative to that file."""

import math
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
DATA = EXPERIMENTS / "data"


@dataclass(frozen=True)
class Experiment:
    suite: Path = DATA / "dev.json"
    methods_dir: Path | None = None
    plugins: tuple[Path, ...] = ()
    methods: tuple[str, ...] = ()
    scenarios: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    families: tuple[str, ...] = ()
    encounters: tuple[str, ...] = ()
    mode: str = "both"
    repeat: int = 3
    seed: int = 42
    order_seed: int | None = None
    horizon: int | None = None
    deadline_ms: float | None = None
    task: str = "control"
    epsilon: float = .001

    def validate(self):
        if self.task not in ("control", "collision", "navigation"):
            raise ValueError("task must be control, collision or navigation")
        if self.task == "control" and self.encounters:
            raise ValueError("encounter filters apply to collision tasks")
        if type(self.epsilon) not in (int, float) or not math.isfinite(self.epsilon) or self.epsilon < 0:
            raise ValueError("epsilon must be finite and nonnegative")
        if self.mode not in ("both", "replay", "closed-loop"):
            raise ValueError("mode must be both, replay, or closed-loop")
        for key in ("repeat", "horizon"):
            value = getattr(self, key)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{key} must be a positive integer")
        for key in ("seed", "order_seed"):
            value = getattr(self, key)
            if value is not None and type(value) is not int:
                raise ValueError(f"{key} must be an integer")
        d = self.deadline_ms
        if d is not None and (type(d) not in (int, float) or not math.isfinite(d) or d <= 0):
            raise ValueError("deadline_ms must be positive and finite")


def read_experiment(name_or_path):
    path = Path(name_or_path)
    if not path.is_file() and path.parent == Path("."):
        path = EXPERIMENTS / (path.name if path.suffix else path.name + ".toml")
    path = path.resolve(strict=True)
    with path.open("rb") as f:
        config = tomllib.load(f)
    description = config.pop("description", "")
    if not isinstance(description, str):
        raise ValueError(f"{path.name}: description must be text")
    unknown = config.keys() - {field.name for field in fields(Experiment)}
    if unknown:
        raise ValueError(f"{path.name}: unknown experiment keys {sorted(unknown)}")
    if "suite" not in config:
        raise ValueError(f"{path.name}: specify suite (path to a JSON dataset)")
    for key in ("suite", "methods_dir"):
        if key in config:
            if not isinstance(config[key], str) or not config[key]:
                raise ValueError(f"{key} must be a path")
            config[key] = path.parent / config[key]
    for key in ("plugins", "methods", "scenarios", "sources", "families", "encounters"):
        if key in config:
            values = config[key]
            if not isinstance(values, list) or not all(isinstance(s, str) and s for s in values):
                raise ValueError(f"{key} must be an array of names or paths")
            config[key] = tuple(path.parent / s for s in values) if key == "plugins" else tuple(values)
    experiment = Experiment(**config)
    experiment.validate()
    return experiment, path, description


def suite_path(path):
    """Keep earlier --suite suites/<file>.json commands working from a checkout."""
    path = Path(path)
    if not path.exists() and (path.parent == Path("suites") or path.resolve().parent == ROOT / "suites"):
        moved = DATA / path.name
        if moved.is_file():
            return moved
    return path
