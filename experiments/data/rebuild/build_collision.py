"""Freeze fixed-normal 2D collision MPC tasks. Only the rebuild needs navground and the network."""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

from navigation_sources import ACME_REV, NAV_REV, acme_sources, acme_tracks, navground_scene


FPS = 10
MOVES = 3
FAMILIES = ("cross", "antipodal")
DEV_WORLDS = 32
TEST_WORLDS = 256


def stable_seed(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def closest(relative):
    """Closest relative vector on each linear chord, vectorized over obstacles."""
    start = relative[:, :-1]
    delta = np.diff(relative, axis=1)
    dd = np.sum(delta * delta, axis=2)
    t = np.divide(-np.sum(start * delta, axis=2), dd, out=np.zeros_like(dd), where=dd > 0)
    return start + np.clip(t, 0, 1)[:, :, None] * delta


def normals(guide, centers):
    rel = guide[None, :, :] - centers
    vec = closest(rel)
    length = np.linalg.norm(vec, axis=2, keepdims=True)
    vec = np.where(length > 1e-10, vec, rel[:, :-1])
    length = np.linalg.norm(vec, axis=2, keepdims=True)
    vec = np.where(length > 1e-10, vec, [1., 0.])
    # Keep binary64 normals just inside the unit disk.
    return (1 - 4 * np.finfo(float).eps) * vec / np.linalg.norm(vec, axis=2, keepdims=True)


def freeze_scene(name, tracks, ego_ids, ordinal, real, origin):
    # A full 2^5 factorial in every 32 simulator worlds, balanced separately per family and split.
    h = (4, 8)[ordinal & 1]
    stride = ((3, 5) if real else (4, 8))[(ordinal >> 1) & 1]
    wanted = (1, 5)[(ordinal >> 2) & 1]
    amax = ((1.4, 2.5) if real else (.18, .5))[(ordinal >> 3) & 1]
    margin = (0., .04 if real else .01)[(ordinal >> 4) & 1]
    vmax = 2.4 if real else .20
    profile = (ordinal // 32 + ordinal.bit_count()) % 4
    target_gap = (1., .08, -.3, -.65)[profile]
    revised = (ordinal // 32 + (ordinal & 31).bit_count()) % 2 == 1
    dt = stride / FPS
    knots = h + MOVES
    ids = sorted(tracks)
    starts = np.array([tracks[key][0] for key in ids])
    ends = np.array([tracks[key][0] + len(tracks[key][1]) for key in ids])
    poses = [tracks[key][1] for key in ids]
    radii = np.array([tracks[key][2] for key in ids])
    candidates = []
    for key in ego_ids:
        e = ids.index(key)
        candidates.extend((e, f) for f in range(starts[e] + stride, ends[e] - (knots - 1) * stride, FPS))
    rng = np.random.default_rng(stable_seed(name))
    best_score, best = np.inf, None
    for idx in rng.permutation(len(candidates))[:220]:
        ego, frame = candidates[idx]
        frames = frame + np.arange(knots) * stride
        neighbors = np.flatnonzero((starts <= frame - stride) & (ends > frames[-1]) & (np.arange(len(ids)) != ego))
        if not len(neighbors):
            continue
        guide = poses[ego][frames - starts[ego]]
        v0 = (guide[0] - poses[ego][frame - stride - starts[ego]]) / dt
        speed = np.linalg.norm(v0)
        if not (.18 if real else .014) <= speed <= vmax or not np.isfinite(guide).all():
            continue
        if np.max(np.linalg.norm(np.diff(guide, axis=0), axis=1)) > (3.0 if real else .21) * dt:
            continue
        actual = np.stack([poses[j][frames - starts[j]] for j in neighbors])
        past = np.stack([poses[j][frame - stride - starts[j]] for j in neighbors])
        # Bound annotation jumps using data only. Retain stationary neighbours.
        motion = np.diff(np.concatenate((past[:, None], actual), axis=1), axis=1)
        good = np.isfinite(motion).all(axis=(1, 2)) & (np.linalg.norm(motion, axis=2).max(axis=1) <= (3.5 if real else .21)*dt)
        neighbors, actual, past = neighbors[good], actual[good], past[good]
        if not len(neighbors):
            continue
        pref = min(1.7, max(.7, speed * 1.15)) if real else (.12 if origin["family"] == "cross" else .08)
        desired = guide[0] + np.arange(knots)[:, None] * dt * v0 * (pref / speed)
        current = actual[:, :h+1]
        if revised:
            current = actual[:, :1] + np.arange(h + 1)[None, :, None] * (actual[:, :1] - past[:, None])
        requirements = radii[ego] + radii[neighbors] + margin
        gap = np.linalg.norm(closest(desired[None, :h+1] - current), axis=2) / requirements[:, None] - 1
        guide_gap = np.linalg.norm(closest(guide[None, :h+1] - current), axis=2) / requirements[:, None] - 1
        near = np.argsort(np.minimum(gap.min(axis=1), guide_gap.min(axis=1)), kind="stable")[:wanted]
        n = normals(guide[:h+1], current[near])
        if np.any(np.sum(n[:, 0] * (guide[0] - current[near, 0]), axis=1) < requirements[near] + 1e-6):
            continue
        minimum = float(gap[near].min())
        if real and minimum > 3:
            continue
        score = abs(minimum - target_gap)
        if profile == 3:
            score -= .25 * np.mean(gap[near].min(axis=0) < .25)
        if score < best_score:
            best_score = score
            best = (ego, frame, neighbors[near], guide, v0, desired, actual[near], past[near], minimum)
    if best is None:
        return None
    ego, frame, near, guide, v0, desired, actual, past, minimum = best
    anchor = guide[0].copy()
    guide, actual, past, desired = (np.round(x - anchor, 8) for x in (guide, actual, past, desired))
    index = np.unravel_index(np.argmin(np.linalg.norm(closest(guide[None, :h+1] - actual[:, :h+1]), axis=2)), (len(near), h))
    dv = actual[index[0], index[1]+1] - actual[index[0], index[1]]
    if np.linalg.norm(dv) < dt * (.15 if real else .012):
        interaction = "stationary"
    else:
        alignment = v0 @ dv / (np.linalg.norm(v0) * np.linalg.norm(dv))
        interaction = "opposing" if alignment < -.6 else "coflow" if alignment > .6 else "crossing"
    updates = []
    for k in range(MOVES):
        forecast = actual[:, k:k+h+1]
        if revised:
            prior = past if k == 0 else actual[:, k-1]
            forecast = np.round(actual[:, k:k+1] + np.arange(h+1)[None, :, None] * (actual[:, k:k+1] - prior[:, None]), 8)
        updates.append({"centers": forecast.tolist(), "normals": normals(guide[k:k+h+1], forecast).tolist()})
    return {
        "id": name, "origin": dict(origin, ego=ids[ego], neighbors=[ids[j] for j in near], frame=int(frame),
                                   stride_frames=stride, anchor_m=anchor.tolist(), interaction=interaction,
                                   nominal_gap_ratio=round(minimum, 6), design_cell=ordinal % 32, risk_band=profile),
        "dt": dt, "horizon": h, "p0": [0., 0.], "v0": np.round(v0, 8).tolist(),
        "reference": desired[1:].tolist(), "robot_radius": float(radii[ego]), "margin": margin,
        "max_accel": amax, "max_speed": vmax, "position_weight": 1 / (h * (2*radii[ego])**2),
        "accel_weight": .02 / (h * amax**2), "radii": radii[near].tolist(), "truth": actual.tolist(),
        "forecast": "updated-velocity" if revised else "recorded", "updates": updates,
    }


def nav_case(args):
    family, yaml, index, seed = args
    group = f"navground-{family}-{seed:05}"
    tracks = navground_scene(yaml, seed)
    origin = dict(source="navground", family=family, group=group, seed=seed, native_fps=FPS,
                  yaml_sha256=hashlib.sha256(yaml.encode()).hexdigest())
    return group, freeze_scene(group, tracks, [str(seed % len(tracks))], index, False, origin)


def write(path, doc):
    payload = (json.dumps(doc, separators=(",", ":"), allow_nan=False) + "\n").encode()
    temp = path.with_suffix(".tmp")
    temp.write_bytes(gzip.compress(payload, compresslevel=6, mtime=0))
    temp.replace(path)


def midstep():
    return {"id": "analytic-midstep", "origin": {"source": "analytic", "family": "midstep", "group": "analytic-midstep",
            "interaction": "stationary"}, "dt": .5, "horizon": 1, "p0": [1.02, 0.], "v0": [-.4, 0.],
            "reference": [[1.02, 0.]], "accel_reference": [[1.6, 0.]], "robot_radius": .25, "radii": [.75],
            "margin": 0., "max_accel": 6., "max_speed": 3., "position_weight": 0., "accel_weight": 1.,
            "truth": [[[0., 0.], [0., 0.]]], "forecast": "recorded",
            "updates": [{"centers": [[[0., 0.], [0., 0.]]], "normals": [[[1., 0.]]]}]}


def main():
    from importlib.metadata import version
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--navground", required=True, type=Path, help="navground 0.7.0 source checkout")
    p.add_argument("--cache", required=True, type=Path, help="cache for pinned ACME track annotations")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "collision")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    rev = subprocess.check_output(["git", "-C", str(args.navground), "rev-parse", "HEAD"], text=True).strip()
    if rev != NAV_REV or version("navground") != "0.7.0":
        raise ValueError("use the pinned navground checkout and Python package 0.7.0")
    subprocess.run(["git", "-C", str(args.navground), "diff", "--quiet", NAV_REV, "--", "navground_examples_yaml/experiment"], check=True)
    docs = {s: {"task": "collision", "version": 1, "split": s, "sources": {"navground": NAV_REV, "acme": ACME_REV},
                "excluded": [], "scenes": []} for s in ("dev", "heldout")}
    for family_index, family in enumerate(FAMILIES):
        yaml = (args.navground / "navground_examples_yaml" / "experiment" / (family + ".yaml")).read_text(encoding="utf-8")
        for split, start, count in (("dev", 0, DEV_WORLDS), ("heldout", 1000, TEST_WORLDS)):
            jobs = [(family, yaml, i, 10000 * family_index + start + i) for i in range(count)]
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for key, case in pool.map(nav_case, jobs, chunksize=4):
                    if case is None:
                        docs[split]["excluded"].append([key, "no eligible moving-ego window"])
                    else:
                        docs[split]["scenes"].append(case)
            print(f"{split} {family}: inspected {count} worlds", flush=True)
    cache, sessions, omitted = acme_sources(args.cache)
    for site, session, reason in omitted:
        docs["dev" if site == "umich" else "heldout"]["excluded"].append([f"acme-{site}-{session}", reason])
    for site, session, group, track, tf in sessions:
        split = "dev" if site == "umich" else "heldout"
        tracks, hashes = acme_tracks(cache, track, tf)
        name = f"acme-{site}-{session}"
        origin = dict(source="acme", family=site, group=f"acme-{site}-{group}", recording=session, native_fps=FPS, **hashes)
        case = freeze_scene(name, tracks, sorted(tracks), stable_seed(name) % 256, True, origin)
        if case is None:
            docs[split]["excluded"].append([name, "no eligible multi-track encounter window"])
        else:
            docs[split]["scenes"].append(case)
    args.out.mkdir(parents=True, exist_ok=True)
    for split, doc in docs.items():
        write(args.out / f"{split}.json.gz", doc)
        print(split, len(doc["scenes"]), "groups", len(doc["excluded"]), "excluded", flush=True)
    smoke = dict(docs["dev"], split="smoke", excluded=[], scenes=[midstep(), docs["dev"]["scenes"][0],
                 next(s for s in docs["dev"]["scenes"] if s["origin"]["family"] == "antipodal"),
                 next(s for s in docs["dev"]["scenes"] if s["origin"]["source"] == "acme")])
    write(args.out / "smoke.json.gz", smoke)


if __name__ == "__main__":
    main()
