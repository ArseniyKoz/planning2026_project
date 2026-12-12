"""Versioned input format. The input values of the benchmark are binary64."""

import gzip
import json
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..scenarios import array


def rational_array(value):
    a = np.asarray(value)
    return np.array([Fraction(float(x)) for x in a.flat], dtype=object).reshape(a.shape)


def vector_data(value, shape, name):
    return array(value, name, shape)


def number(value, name, *, positive=False):
    x = float(value)
    if not np.isfinite(x) or x < 0 or (positive and x == 0):
        raise ValueError(f"invalid {name}: {value}")
    return x


@dataclass(frozen=True)
class Tolerances:
    clearance: Fraction = Fraction("1e-7")  # metres
    speed: Fraction = Fraction("1e-7")      # m/s, per coordinate
    accel: Fraction = Fraction("1e-7")      # m/s², per coordinate


@dataclass(frozen=True)
class Obstacle:
    radius: float
    centers: np.ndarray
    normals: np.ndarray
    start: int = 0  # first observed knot in the prediction window
    name: str = ""
    wall: bool = False  # an inward unit normal defines a static half-plane

    def pieces(self):
        """One constraint per observed interval, or at a lone observed knot."""
        for i, normal in enumerate(self.normals):
            end = self.centers[i + 1] if i + 1 < len(self.centers) else None
            yield self.start + i, normal, self.centers[i], end


@dataclass(frozen=True)
class Case:
    id: str
    dt: float
    p0: np.ndarray
    v0: np.ndarray
    reference: np.ndarray
    accel_reference: np.ndarray
    position_weight: float
    accel_weight: float
    max_accel: float
    max_speed: float
    robot_radius: float
    margin: float
    obstacles: tuple[Obstacle, ...]
    tolerances: Tolerances = Tolerances()
    epsilon: Fraction | None = None
    deadline_ms: float | None = None

    @property
    def horizon(self):
        return len(self.reference)

    def executed_stage_cost(self, position, acceleration):
        """Undo horizon averaging when accumulating the cost of one executed action."""
        dp = position - self.reference[0]
        da = acceleration - self.accel_reference[0]
        return float(self.horizon * (self.position_weight * (dp @ dp) + self.accel_weight * (da @ da)))

    def collision_pieces(self):
        """Flatten in exactly the order used by emit().violations and Model.pairs."""
        for obstacle in self.obstacles:
            for k, normal, start, end in obstacle.pieces():
                yield obstacle, k, normal, start, end

    def rational(self):
        scalars = ("dt", "position_weight", "accel_weight", "max_accel", "max_speed",
                   "robot_radius", "margin")
        values = {name: Fraction(getattr(self, name)) for name in scalars}
        for name in ("p0", "v0", "reference", "accel_reference"):
            values[name] = rational_array(getattr(self, name))
        obstacles = tuple(replace(o, radius=Fraction(o.radius), centers=rational_array(o.centers),
                                  normals=rational_array(o.normals)) for o in self.obstacles)
        return replace(self, obstacles=obstacles, **values)


def read_case(data):
    name = data["id"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("each case needs a nonempty id")
    n = len(data["reference"])
    if n < 1:
        raise ValueError(f"{name}: the horizon must be positive")
    obstacles = []
    for raw in data["obstacles"]:
        normals = vector_data(raw["normals"], (n, 2), "normals").copy()
        lengths = np.linalg.norm(normals, axis=1)
        if np.max(np.abs(lengths - 1)) > 1e-12:
            raise ValueError(f"{name}: each separation normal must be a unit vector")
        # A supplied unit direction may round outwards. Freeze it just inside
        # the unit disk before handing exactly the same normal to every method.
        eps = np.finfo(float).eps
        for i in np.flatnonzero(lengths >= 1 - 4*eps):
            if sum(Fraction(float(x))**2 for x in normals[i]) > 1:
                normals[i] *= (1 - 4*eps) / lengths[i]
        obstacles.append(Obstacle(number(raw["radius"], "radius"),
                                  vector_data(raw["centers"], (n + 1, 2), "centers"), normals))
    return Case(
        name, number(data["dt"], "dt", positive=True),
        vector_data(data["p0"], (2,), "p0"), vector_data(data["v0"], (2,), "v0"),
        vector_data(data["reference"], (n, 2), "reference"),
        vector_data(data.get("accel_reference", np.zeros((n, 2))), (n, 2), "accel_reference"),
        number(data["position_weight"], "position_weight"),
        number(data["accel_weight"], "accel_weight", positive=True),
        number(data["max_accel"], "max_accel", positive=True),
        number(data["max_speed"], "max_speed", positive=True),
        number(data["robot_radius"], "robot_radius"), number(data["margin"], "margin"),
        tuple(obstacles),
    )


@dataclass(frozen=True)
class Scene:
    id: str
    origin: dict
    forecast: str
    windows: tuple[Case, ...]
    truth: np.ndarray  # source motion, independent of the predictions


def nominal_encounters(case):
    """Proximity of the straight reference chords, before any optimization."""
    guide = np.vstack((case.p0, case.reference))
    pairs = longest = 0
    close_agents = set()
    for i, obs in enumerate(case.obstacles):
        rel = guide[obs.start:obs.start+len(obs.centers)] - obs.centers
        delta = np.diff(rel, axis=0)
        denom = np.sum(delta**2, axis=1)
        t = np.divide(-np.sum(rel[:-1]*delta, axis=1), denom, out=np.zeros_like(denom), where=denom > 0)
        if obs.wall:
            at_knots = rel @ obs.normals[0]
            distance = np.minimum(at_knots[:-1],at_knots[1:]) if len(at_knots)>1 else at_knots
        elif len(rel) == 1:
            distance = np.linalg.norm(rel,axis=1)
        else:
            distance = np.linalg.norm(rel[:-1] + np.clip(t, 0, 1)[:, None]*delta, axis=1)
        near = distance <= 1.25 * (case.robot_radius + obs.radius + case.margin)
        if near.any() and not obs.wall:
            close_agents.add(obs.name or i)
        pairs += int(near.sum())
        streak = 0
        for flag in near:
            streak = streak + 1 if flag else 0
            longest = max(longest, streak)
    return dict(near_pairs=pairs, near_neighbors=len(close_agents), longest_near_run=longest,
                exposure="persistent" if longest >= 2 else "isolated" if pairs else "clear")


def validate_origin(origin):
    if not isinstance(origin, dict) or not all(isinstance(origin.get(k), str) and origin[k]
                                                for k in ("group", "family", "source", "interaction")):
        raise ValueError("each scene needs source, family, group and interaction labels")


def read_scene(raw, *, first_window_only=False):
    h, count, radii = raw["horizon"], len(raw["updates"]), raw["radii"]
    if type(h) is not int or h < 1 or count < 1:
        raise ValueError("expected a positive horizon and at least one decision window")
    total = h + count - 1
    refs = vector_data(raw["reference"], (total, 2), "reference")
    accel_ref = vector_data(raw.get("accel_reference", np.zeros_like(refs)), (total, 2), "accel_reference")
    if not radii and len(raw["truth"]):
        raise ValueError("unexpected source tracks for an empty obstacle set")
    truth = vector_data(raw["truth"], (len(radii), total + 1, 2), "truth") if radii else np.empty((0, total+1, 2))
    origin = raw["origin"]
    validate_origin(origin)
    windows = []
    updates = raw["updates"][:1] if first_window_only else raw["updates"]
    for k, update in enumerate(updates):
        obstacles = [dict(radius=r, centers=c, normals=n) for r, c, n in
                     zip(radii, update["centers"], update["normals"], strict=True)]
        case = read_case(dict(raw, reference=refs[k:k+h], accel_reference=accel_ref[k:k+h], obstacles=obstacles))
        for j, obstacle in enumerate(case.obstacles):
            if not np.allclose(obstacle.centers[0], truth[j, k], rtol=0, atol=1e-8):
                raise ValueError(f"{case.id}: forecast starts at a different observed position")
            if raw["forecast"] == "recorded" and not np.allclose(obstacle.centers, truth[j, k:k+h+1], rtol=0, atol=1e-8):
                raise ValueError(f"{case.id}: recorded forecast differs from source knots")
        windows.append(case)
    return Scene(raw["id"], dict(origin, **nominal_encounters(windows[0])), raw["forecast"], tuple(windows), truth)


def read_suite(path: Path, *, sources=(), families=(), encounters=(), scenarios=(), first_window_only=False):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or data.get("task") != "collision" or data["version"] != 1:
        raise ValueError("expected a version-1 collision suite")
    items = data["scenes"]
    for item in items:
        if not isinstance(item["id"], str) or not item["id"].strip():
            raise ValueError("each case needs a nonempty id")
        validate_origin(item["origin"])
    if (not items or len({item["id"] for item in items}) != len(items)
            or len({item["origin"]["group"] for item in items}) != len(items)):
        raise ValueError("expected one uniquely named scene per source group")
    for key, selected in (("source", sources), ("family", families), ("interaction", encounters)):
        if selected:
            available = {item["origin"][key] for item in items}
            if set(selected) - available:
                raise ValueError(f"unknown collision {key}; available: {sorted(available)}")
            items = [item for item in items if item["origin"][key] in selected]
    if scenarios:
        selected = set(scenarios)
        missing = selected - {item["id"] for item in items}
        if missing:
            raise ValueError(f"unknown collision scenes {sorted(missing)}; use --list-scenarios")
        items = [item for item in items if item["id"] in selected]
    return data, [read_scene(item, first_window_only=first_window_only) for item in items]
