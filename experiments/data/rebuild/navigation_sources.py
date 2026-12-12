"""Rebuild inputs only. Read metric disc tracks from navground and ACME."""

import hashlib
import json
import re
import tempfile
import time
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np


NAV_REV = "3d3e30bbb0a0a01df20ae471a7d49b23a5f1b953"
ACME_REV = "a0f117c11a1aee25413da95cf8612f5f8209c171"
HF = "https://huggingface.co"
DATASET = "acmesocnavdataset/ACME-dataset"
BEV = "BEV/BEV_annotations/trajectory-transform"


def fetch(url, dest, refresh=False):
    if refresh or not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    content = response.read()
                with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as handle:
                    temp = Path(handle.name)
                    handle.write(content)
                try:
                    temp.replace(dest)
                finally:
                    temp.unlink(missing_ok=True)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
    return dest.read_bytes()


def acme_index(cache, site, kind):
    folder = f"{BEV}/{kind}/{site}"
    url = f"{HF}/api/datasets/{DATASET}/tree/{ACME_REV}/{folder}?limit=1000"
    rows = json.loads(fetch(url, cache / f"index-{site}-{kind}.json"))
    if any(Path(row["path"]).parent.as_posix() != folder for row in rows):
        raise ValueError(f"unexpected path in source index: {folder}")
    return {Path(row["path"]).stem.removesuffix("_homography"): row for row in rows
            if row["type"] == "file" and row["path"].endswith(".toml" if kind == "trajectories" else "_homography.txt")}


def acme_file(cache, row):
    path = row["path"]
    expected = row.get("lfs", {}).get("oid")
    for refresh in (False, True):
        content = fetch(f"{HF}/datasets/{DATASET}/resolve/{ACME_REV}/{quote(path)}", cache / path, refresh)
        sha = hashlib.sha256(content).hexdigest()
        git_blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        if len(content) == row["size"] and (sha == expected if expected else git_blob == row["oid"]):
            return cache / path, sha
    raise ValueError(f"upstream checksum mismatch: {path}")


def acme_sources(cache):
    cache = cache / ("acme-" + ACME_REV)
    result, omitted = [], []
    for site in ("umich", "bonn", "gmu"):
        tracks = acme_index(cache, site, "trajectories")
        transforms = acme_index(cache, site, "homographies")
        chosen = set()
        for session in sorted(tracks):
            group = re.sub(r"_BEV\d+", "", session) if site == "umich" else session
            if session not in transforms:
                omitted.append([site, session, "no matching published homography"])
                continue
            if group in chosen:
                omitted.append([site, session, "additional camera of the same recording"])
                continue
            chosen.add(group)
            result.append((site, session, group, tracks[session], transforms[session]))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda row: acme_file(cache, row), [r for *_, track, tf in result for r in (track, tf)]))
    return cache, result, omitted


def acme_tracks(cache, track_row, transform_row):
    track_file, track_hash = acme_file(cache, track_row)
    tf_file, tf_hash = acme_file(cache, transform_row)
    matrix = np.loadtxt(tf_file).reshape(3, 3)
    with track_file.open("rb") as f:
        raw = tomllib.load(f)
    tracks = {}
    for name in sorted(raw):
        row = raw[name]
        if not name.startswith("human") or "trajectories" not in row:
            continue
        pixels = np.asarray(row["trajectories"], dtype=float).reshape(-1, 2)
        if len(pixels) < 3:
            continue
        homogeneous = np.column_stack((pixels, np.ones(len(pixels)))) @ matrix.T
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = homogeneous[:, :2] / homogeneous[:, 2:]
        # Fixed three-frame smoothing. Frame indices refer to the central measurement.
        xy = (xy[:-2] + 2 * xy[1:-1] + xy[2:]) / 4
        tracks[name] = (int(row.get("traj_start", 0)) + 1, xy, .25)
    return tracks, {"track_file": track_row["path"], "homography_file": transform_row["path"],
                    "track_sha256": track_hash, "homography_sha256": tf_hash}


def navground_scene(yaml, seed):
    from navground import sim

    experiment = sim.Experiment.load(yaml)
    run = experiment.run_once(seed)
    xy = np.asarray(run.poses)
    # Row zero is the first recorded post-step pose, at native frame 1.
    return {str(i): (1, np.array(xy[:, i, :2], dtype=float, copy=True), float(a.radius))
            for i, a in enumerate(run.world.agents)}
