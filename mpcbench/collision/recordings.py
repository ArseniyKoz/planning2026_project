"""Full native tracks. A scene is materialized one recording and one decision at a time."""

import gzip
import hashlib
import io
import itertools
import json
import math
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .checker import minimum_quadratic, physical_clearance
from .problem import Case, Obstacle, Tolerances


def load_catalog(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        catalog = json.load(file)
    if catalog["format"] != "full-navigation-v1":
        raise ValueError("unsupported full-recording format")
    packs = catalog["packs"]
    names = {p["name"] for p in packs}
    if len(names) != len(packs):
        raise ValueError("duplicate recording pack name")
    for pack in [*packs, *([catalog["originals"]] if "originals" in catalog else [])]:
        name = pack["name"]
        if (
            not name.endswith(".zip")
            or any(c in name for c in "/\\:")
            or name in (".", "..")
            or pack["bytes"] <= 0
            or len(pack["sha256"]) != 64
        ):
            raise ValueError("invalid recording pack name or digest")
    rows = catalog["recordings"]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("recording IDs must be unique")
    for row in rows:
        if (
            not row["id"]
            or any(c in row["id"] for c in "/\\:")
            or row["pack"] not in names
            or row["units"] not in ("m", "pixel")
            or row["first"] > row["last"]
            or row["intervals"] < 0
        ):
            raise ValueError(f"invalid recording entry: {row['id']}")
    if {r["pack"] for r in rows} != names:
        raise ValueError("the catalogue contains a pack without any recordings")
    return catalog


def select_recordings(catalog, config):
    rows = catalog["recordings"]
    for field, selected in (
        ("source", config.sources),
        ("family", config.families),
        ("id", config.scenarios),
    ):
        if selected:
            available = {r[field] for r in rows}
            missing = set(selected) - available
            if missing:
                hint = (
                    "use --list-scenarios with the same filters"
                    if field == "id"
                    else "available: " + ", ".join(sorted(available))
                )
                raise ValueError(f"unknown recording {field}: {sorted(missing)}; {hint}")
            rows = [r for r in rows if r[field] in selected]
    return rows


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_originals(catalog, directory):
    """Compare every original observation/calibration/YAML with its pinned source digest."""
    expected = {}

    def remember(path, digest):
        if path in expected and expected[path] != digest:
            raise ValueError(f"{path}: conflicting original source digests in the catalogue")
        expected[path] = digest

    for row in catalog["recordings"]:
        if row["source"] == "navground":
            remember(f"navground_examples_yaml/experiment/{row['family']}.yaml", row["source_sha256"])
        else:
            remember(row["source_path"], row["source_sha256"])
            for kind in ("homography", "intrinsics"):
                if path := row.get(kind + "_path"):
                    remember(path, row[kind + "_sha256"])
    with zipfile.ZipFile(directory / catalog["originals"]["name"]) as archive:
        for path, digest in expected.items():
            with archive.open(path) as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                    raise ValueError(f"{path}: original source digest mismatch")
    return len(expected)


def verify_pack_inventory(catalog, selected, directory):
    """Check all recording names in each audited pack, even for a filtered audit."""
    needed = {r["pack"] for r in selected}
    expected = {name: set() for name in needed}
    for r in catalog["recordings"]:
        if r["pack"] in needed:
            expected[r["pack"]].add(r["id"] + ".npz")
    for name in sorted(needed):
        try:
            with zipfile.ZipFile(directory / name) as archive:
                entries = [member for member in archive.namelist() if member.endswith(".npz")]
        except zipfile.BadZipFile as exc:
            raise ValueError(f"{name}: unreadable recording pack") from exc
        if len(entries) != len(expected[name]) or set(entries) != expected[name]:
            raise ValueError(f"{name}: archive members differ from the recording catalogue")


def prepare(catalog, rows, directory, originals=False):
    directory.mkdir(parents=True, exist_ok=True)
    needed = {r["pack"] for r in rows}
    packs = list(catalog["packs"])
    if originals:
        packs.append(catalog["originals"])
        needed.add(catalog["originals"]["name"])
    for pack in packs:
        name = pack["name"]
        if name not in needed:
            continue
        path = directory / name
        if path.is_file() and path.stat().st_size == pack["bytes"] and file_hash(path) == pack["sha256"]:
            continue
        gh = shutil.which("gh")
        if gh is None:
            raise ValueError(
                f"Missing verified {path}. Install the GitHub CLI and sign in, or copy this release asset there."
            )
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            downloaded = Path(tmp) / name
            proc = subprocess.run(
                [
                    gh,
                    "release",
                    "download",
                    catalog["release"],
                    "--repo",
                    catalog["repository"],
                    "--pattern",
                    name,
                    "--dir",
                    tmp,
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode:
                raise ValueError(f"could not download {name}: {proc.stderr.strip()}")
            if downloaded.stat().st_size != pack["bytes"] or file_hash(downloaded) != pack["sha256"]:
                raise ValueError(f"{name}: release checksum mismatch")
            downloaded.replace(path)


@dataclass(frozen=True)
class Segment:
    name: str
    start: int
    xy: np.ndarray
    radius: float

    @property
    def last(self):
        return self.start + len(self.xy) - 1


def _array_inventory(data, coords):
    ids, offsets, frames = (data[key] for key in ("ids", "offsets", "frames"))
    if ids.ndim != 1 or len(set(ids)) != len(ids):
        raise ValueError("expected unique participant IDs")
    if (
        offsets.shape != (len(ids) + 1,)
        or offsets.dtype.kind not in "iu"
        or offsets[0] != 0
        or np.any(offsets[1:] < offsets[:-1])
    ):
        raise ValueError("invalid participant observation offsets")
    if (
        frames.ndim != 1
        or frames.dtype.kind not in "iu"
        or not len(frames)
        or offsets[-1] != len(frames)
        or data[coords].shape != (len(frames), 2)
    ):
        raise ValueError("positions, frames and participant offsets have different lengths")
    if (
        data["radii"].shape != (len(ids),)
        or not np.isfinite(data["radii"]).all()
        or np.any(data["radii"] <= 0)
    ):
        raise ValueError("participant radii must be finite and positive")
    if data["period"].shape != (2,) or not np.isfinite(data["period"]).all() or np.any(data["period"] < 0):
        raise ValueError("invalid periodic world dimensions")
    walls = data["walls"]
    if walls.ndim != 2 or walls.shape[1] != 3 or not np.isfinite(walls).all():
        raise ValueError("invalid wall geometry")
    h = data["homography"]
    if h.shape not in ((0, 3), (3, 3)) or (
        len(h) and (not np.isfinite(h).all() or np.linalg.matrix_rank(h) != 3)
    ):
        raise ValueError("invalid stored homography")
    return dict(
        tracks=len(ids),
        observations=len(frames),
        observed_tracks=int(np.count_nonzero(np.diff(offsets))),
        first=int(frames.min()),
        last=int(frames.max()),
    )


class Recording:
    def __init__(self, row, data, calibration=None):
        self.row = row
        self.dt = row["dt"]
        self.period = data["period"]
        self.walls = data["walls"]
        self.ids = tuple(str(x) for x in data["ids"])
        self.observation_counts = np.diff(data["offsets"])
        self.metric = row["units"] == "m" or calibration is not None
        xy = np.asarray(data["undistorted_xy"] if "undistorted_xy" in data else data["xy"], dtype=float)
        homography = data["homography"] if calibration is None else calibration
        if calibration is None and "shared_homography" in row:
            homography = np.asarray(row["shared_homography"])
        if len(homography):
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                world = xy @ homography[:, :2].T + homography[:, 2]
                xy = world[:, :2] / world[:, 2:]
        # All original samples are in the asset. A gap or conflicting timestamp
        # splits the metric track rather than inventing a connecting trajectory.
        self.segments = []
        self.by_actor = {name: [] for name in self.ids}
        duplicate_observations = 0
        for i, name in enumerate(self.ids):
            first, end = data["offsets"][i : i + 2]
            frames, positions = data["frames"][first:end], xy[first:end]
            order = np.argsort(frames, kind="stable")
            frames, positions = frames[order], positions[order]
            if not len(frames):
                continue
            duplicates = np.diff(frames) == 0
            ambiguous = np.r_[False, duplicates] | np.r_[duplicates, False]
            duplicate_observations += int(np.count_nonzero(ambiguous))
            good = np.isfinite(positions).all(axis=1) & ~ambiguous
            frames, positions = frames[good], positions[good]
            limits = np.r_[0, np.flatnonzero(np.diff(frames) != 1) + 1, len(frames)]
            for lo, hi in zip(limits[:-1], limits[1:]):
                if lo == hi:
                    continue
                points = positions[lo:hi].copy()
                for axis, period in enumerate(self.period):
                    if period:
                        displacement = np.diff(points[:, axis])
                        displacement -= period * np.rint(displacement / period)
                        points[1:, axis] = points[0, axis] + np.cumsum(displacement)
                segment = Segment(name, int(frames[lo]), points, float(data["radii"][i]))
                self.by_actor[name].append(segment)
                self.segments.append(segment)
        self.starts = np.array([s.start for s in self.segments])
        self.ends = np.array([s.last for s in self.segments])
        self.duplicate_observations = duplicate_observations
        if calibration is None and sum(s.last - s.start for s in self.segments) != row["intervals"]:
            raise ValueError(f"{row['id']}: decoded timeline differs from the catalogue")

    @classmethod
    def load(cls, row, directory, calibration=None):
        try:
            with zipfile.ZipFile(directory / row["pack"]) as archive:
                payload = archive.read(row["id"] + ".npz")
            if hashlib.sha256(payload).hexdigest() != row["sha256"]:
                raise ValueError("recording checksum mismatch")
            with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
                coords = "undistorted_xy" if "undistorted_xy" in arrays.files else "xy"
                keys = ("ids", "offsets", "frames", "radii", "walls", "period", "homography", coords)
                data = {k: arrays[k] for k in keys}
                if coords != "xy" and arrays["xy"].shape != data[coords].shape:
                    raise ValueError("raw and corrected observations have different shapes")
            actual = _array_inventory(data, coords)
            actual["bytes"] = len(payload)
            record = cls(row, data, calibration)
            actual["duplicate_observations"] = record.duplicate_observations
            if calibration is None:
                actual["isolated_points"] = sum(len(s.xy) == 1 for s in record.segments)
            for key, value in actual.items():
                if key in row and row[key] != value:
                    raise ValueError(f"catalogue {key}={row[key]}, decoded {value}")
            return record
        except (KeyError, ValueError, zipfile.BadZipFile) as exc:
            raise ValueError(f"{row['id']}: {exc}") from exc

    def coverage(self):
        counts = dict(
            observed_positions=int(self.observation_counts.sum()),
            usable_metric_positions=0,
            usable_metric_intervals=0,
            acme_steps_above_5mps=None,
            acme_positions_outside_25m_box=None,
        )
        if self.metric:
            counts["usable_metric_positions"] = sum(len(s.xy) for s in self.segments)
            counts["usable_metric_intervals"] = sum(s.last - s.start for s in self.segments)
            if self.row["source"] == "acme":
                counts["acme_steps_above_5mps"] = sum(
                    int(np.count_nonzero(np.linalg.norm(np.diff(s.xy, axis=0), axis=1) > 5 * self.dt))
                    for s in self.segments
                )
                counts["acme_positions_outside_25m_box"] = sum(
                    int(np.any(abs(s.xy) > 25, axis=1).sum()) for s in self.segments
                )
        return counts

    def case(self, ego, frame, horizon, state=None):
        if not self.metric:
            raise ValueError(
                f"{self.row['id']} has pixel coordinates without a published metric calibration"
            )
        if not ego.start <= frame < ego.last:
            raise ValueError("decision needs two consecutive ego observations")
        h = min(horizon, ego.last - frame)
        offset = frame - ego.start
        anchor = ego.xy[offset]
        guide = ego.xy[offset : offset + h + 1] - anchor
        if state is None:
            v0 = (anchor - ego.xy[offset - 1]) / self.dt if offset else guide[1] / self.dt
            p0 = np.zeros(2)
        else:
            p0, v0 = state[0] - anchor, state[1]
        normal_guide = guide if state is None else guide + np.linspace(1.0, 0.0, h + 1)[:, None] * p0
        is_sim = self.row["source"] == "navground"
        vmax, amax = (0.2, 0.5) if is_sim else (2.4, 2.5)
        obs = []
        active = np.flatnonzero((self.starts <= frame + h) & (self.ends >= frame))
        for index in active:
            other = self.segments[index]
            if other.name == ego.name:
                continue
            start, end = max(frame, other.start), min(frame + h, other.last)
            centers = other.xy[start - other.start : end - other.start + 1] - anchor
            guides = normal_guide[start - frame : end - frame + 1]
            reach = (vmax + float(Tolerances().speed)) * ((end - frame) * self.dt)
            for shift in periodic_shifts(self.period, centers, p0, reach, ego.radius + other.radius):
                image = centers + shift
                obs.append(
                    Obstacle(other.radius, image, directions(guides, image), start - frame, other.name)
                )
        for nx, ny, boundary in self.walls:
            normal = np.array([nx, ny])
            point = (boundary - normal @ anchor) * normal
            obs.append(Obstacle(0.0, np.tile(point, (h + 1, 1)), np.tile(normal, (h, 1)), 0, "wall", True))
        case_id = f"{self.row['id']}:{ego.name}:{frame}"
        return Case(
            case_id,
            self.dt,
            p0,
            v0,
            guide[1:],
            np.zeros((h, 2)),
            1 / (h * (2 * ego.radius) ** 2),
            0.02 / (h * amax**2),
            amax,
            vmax,
            ego.radius,
            0.0,
            tuple(obs),
        )


def directions(guide, centers):
    rel = guide - centers
    if len(rel) == 1:
        nearest = rel.copy()
    else:
        delta = np.diff(rel, axis=0)
        den = np.sum(delta**2, axis=1)
        t = np.divide(-np.sum(rel[:-1] * delta, axis=1), den, out=np.zeros_like(den), where=den > 0)
        nearest = rel[:-1] + np.clip(t, 0.0, 1.0)[:, None] * delta
        nearest = np.where(np.linalg.norm(nearest, axis=1)[:, None] > 1e-10, nearest, rel[:-1])
    length = np.linalg.norm(nearest, axis=1)
    nearest[length <= 1e-10] = (1.0, 0.0)
    return (1 - 4 * np.finfo(float).eps) * nearest / np.linalg.norm(nearest, axis=1)[:, None]


def periodic_shifts(period, centers, p0, reach, radii):
    """Include every image that may be nearest to a reachable position, and every disc."""
    shifts = []
    for axis, length in enumerate(period):
        if not length:
            shifts.append([0.0])
            continue
        padding = max(0.5 * length, radii) + reach + 1e-9
        lo = math.ceil((p0[axis] - padding - centers[:, axis].max()) / length)
        hi = math.floor((p0[axis] + padding - centers[:, axis].min()) / length)
        shifts.append([i * length for i in range(lo, hi + 1)])
    return itertools.product(*shifts)


def apply_recorded(case, action):
    """Execute one interval against the native source, including births at its end."""
    h = case.dt
    p = case.p0 + h * case.v0 + 0.5 * h * h * action
    v = case.v0 + h * action
    distances = []
    for obs in case.obstacles:
        if obs.start > 1:
            continue
        r = case.robot_radius + obs.radius
        if obs.start == 1 or len(obs.centers) == 1:
            at = p if obs.start == 1 else case.p0
            distances.append(float(np.linalg.norm(at - obs.centers[0])) - r)
        else:
            a = case.p0 - obs.centers[0]
            b = h * case.v0 - (obs.centers[1] - obs.centers[0])
            c = 0.5 * h * h * action
            if obs.wall:
                n = obs.normals[0]
                distances.append(minimum_quadratic(n @ a - r, n @ b, n @ c)[0])
            else:
                distances.append(physical_clearance(a, b, c, r))
    return p, v, min(distances, default=None)
