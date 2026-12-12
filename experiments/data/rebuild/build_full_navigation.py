"""Freeze complete source recordings into independently downloadable corpus packs."""

import argparse
import gzip
import hashlib
import io
import json
import multiprocessing
import os
import subprocess
import tempfile
import tomllib
import zipfile
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np

from navigation_sources import ACME_REV, BEV, DATASET, HF, NAV_REV, acme_file, fetch


TAG = "navigation-corpus-v1"
FAMILIES = ("cross", "antipodal", "corridor", "cross_torus")
SITES = ("bonn", "cmu", "gmu", "keio", "nus", "short-term", "umich")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_record(folder, row, names, tracks, frames, radii, calibration, period, walls, extra=None):
    if not names or len(set(names)) != len(names):
        raise ValueError(f"{row['id']}: missing or duplicate participant identifiers")
    offsets = np.cumsum([0, *(len(t) for t in tracks)], dtype=np.int64)
    if any(len(x) != len(f) for x, f in zip(tracks, frames, strict=True)):
        raise ValueError(f"{row['id']}: observation and timestamp counts differ")
    points = np.concatenate(tracks)
    times = np.concatenate(frames)
    if not len(times):
        raise ValueError(f"{row['id']}: no time-stamped positions")
    path = folder / (row["id"] + ".npz")
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(
            stream,
            ids=np.asarray(names),
            offsets=offsets,
            xy=points,
            frames=times,
            radii=np.asarray(radii),
            homography=np.asarray(calibration).reshape(-1, 3),
            period=np.asarray(period),
            walls=np.asarray(walls).reshape(-1, 3),
            **(extra or {}),
        )
    path.with_suffix(".tmp").replace(path)
    row.update(
        tracks=len(names),
        observed_tracks=sum(bool(len(t)) for t in tracks),
        observations=len(times),
        first=int(times.min()),
        last=int(times.max()),
        sha256=sha(path),
        bytes=path.stat().st_size,
    )
    # Count original consecutive observations, with gaps and ambiguous duplicates excluded.
    intervals = singles = ambiguous = 0
    projected_input = points if not extra or "undistorted_xy" not in extra else extra["undistorted_xy"]
    for i, stamps in enumerate(frames):
        xy = projected_input[offsets[i] : offsets[i + 1]]
        stamp, counts = np.unique(stamps, return_counts=True)
        ambiguous += int(sum(counts[counts > 1]))
        valid = np.isfinite(xy).all(axis=1)
        if len(calibration):
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                projected = xy @ calibration[:, :2].T + calibration[:, 2]
                valid &= np.isfinite(projected[:, :2] / projected[:, 2:]).all(axis=1)
        unique = np.intersect1d(stamps[valid], stamp[counts == 1], assume_unique=False)
        connected = np.diff(unique) == 1
        intervals += int(np.count_nonzero(connected))
        if len(unique):
            singles += int(np.count_nonzero(~np.r_[False, connected] & ~np.r_[connected, False]))
    row.update(intervals=intervals, isolated_points=singles, duplicate_observations=ambiguous)
    return row


def make_world(job):
    from navground import sim

    folder, family, source, seed, split = job
    experiment = sim.Experiment.load(source.decode())
    run = experiment.init_run(seed)
    world = run.world
    initial = np.stack([a.pose.position for a in world.agents])
    initial_yaw = np.array([a.pose.orientation for a in world.agents], dtype=initial.dtype)
    radii = [float(a.radius) for a in world.agents]
    period = [float(lattice[1]) if (lattice := world.get_lattice(axis)) else 0.0 for axis in (0, 1)]
    walls = []
    for wall in world.walls:
        lo, hi = wall.line.p1, wall.line.p2
        if family != "corridor" or lo[1] != hi[1]:
            raise ValueError("unexpected source wall geometry")
        # The source tiles these horizontal walls along the periodic corridor.
        inward = 1.0 if lo[1] == 0 else -1.0
        walls.append([0.0, inward, inward * float(lo[1])])
    run.run()
    poses = np.asarray(run.poses)
    steps = run.recorded_steps
    if not 0 < steps <= run.maximal_steps or poses.shape != (steps, len(radii), 3):
        raise ValueError(f"{family}/{seed}: inconsistent native pose log {poses.shape} for {steps} steps")
    xy = np.concatenate((initial[None], poses[:, :, :2]), axis=0).transpose(1, 0, 2)
    name = f"navground-{family}-{seed:05d}"
    row = dict(
        id=name,
        source="navground",
        family=family,
        group=name,
        split=split,
        seed=seed,
        dt=0.1,
        units="m",
        maximal_steps=run.maximal_steps,
        native_steps=steps,
        source_sha256=hashlib.sha256(source).hexdigest(),
    )
    stamps = np.arange(steps + 1, dtype=np.int32)
    yaw = np.concatenate((initial_yaw[None], poses[:, :, 2]), axis=0).T.ravel()
    return save_record(
        folder,
        row,
        [str(i) for i in range(len(radii))],
        xy,
        [stamps] * len(radii),
        radii,
        [],
        period,
        walls,
        {"yaw": yaw},
    )


def make_view(job):
    folder, cache, site, track_row, map_row, intrinsics = job
    path, track_hash = acme_file(cache, track_row)
    calibration, map_hash = [], None
    if map_row is not None:
        map_path, map_hash = acme_file(cache, map_row)
        calibration = np.loadtxt(map_path).reshape(3, 3)
        if not np.isfinite(calibration).all() or np.linalg.matrix_rank(calibration) != 3:
            raise ValueError(f"invalid homography {map_path}")
    with path.open("rb") as file:
        data = tomllib.load(file)
    names, tracks, frames = [], [], []
    alternate_frames = {}
    for name, item in sorted(data.items()):
        if not isinstance(item, dict) or (
            "trajectories" not in item and not name.startswith(("human", "robot"))
        ):
            continue
        xy = np.asarray(item.get("trajectories", []), dtype=float).reshape(-1, 2)
        stamps = item.get("frame_number")
        if stamps is None or len(stamps) != len(xy):
            # The authors' pixel_trajectories reader positions the full array at traj_start.
            # Edited tracks can retain a longer or shorter annotation index. Keep it too.
            if stamps is not None:
                alternate_frames[name] = stamps
            start = int(item.get("traj_start", 0))
            stamps = range(start, start + len(xy))
        fr = np.asarray(stamps)
        if len(fr) and (
            not np.issubdtype(fr.dtype, np.integer) or fr.min() < -(2**31) or fr.max() >= 2**31
        ):
            raise ValueError(f"{path.name}/{name}: invalid native timestamps")
        names.append(name)
        tracks.append(xy)
        frames.append(fr.astype(np.int32))
    name = f"acme-{site}-{path.stem}"
    row = dict(
        id=name,
        source="acme",
        family=site,
        group=f"acme-site-{site}",
        split="recorded",
        dt=0.1,
        units="m" if map_row else "pixel",
        source_path=track_row["path"],
        source_sha256=track_hash,
        homography_path=map_row["path"] if map_row else None,
        homography_sha256=map_hash,
        mismatched_frame_lists=len(alternate_frames),
    )
    extra = {
        "original_mismatched_frames": np.frombuffer(json.dumps(alternate_frames).encode(), dtype=np.uint8)
    }
    if intrinsics is not None:
        import cv2

        ipath, row["intrinsics_sha256"] = acme_file(cache, intrinsics)
        row["intrinsics_path"] = intrinsics["path"]
        rows = [
            np.fromstring(line.replace("[", " ").replace("]", " "), sep=" ")
            for line in ipath.read_text().splitlines()
            if line.strip()
        ]
        camera, coeffs = np.stack(rows[:3]), rows[3]
        extra["undistorted_xy"] = cv2.undistortPoints(
            np.concatenate(tracks).reshape(-1, 1, 2), camera, coeffs, P=camera
        ).reshape(-1, 2)
    return save_record(
        folder, row, names, tracks, frames, [0.25] * len(names), calibration, [0.0, 0.0], [], extra
    )


def source_files(cache, kind):
    stem = f"{BEV}/{kind}"
    url = f"{HF}/api/datasets/{DATASET}/tree/{ACME_REV}/{stem}?recursive=true&limit=1000"
    rows = json.loads(fetch(url, cache / f"{kind}-v1-index.json"))
    if len(rows) >= 1000:
        raise ValueError("upstream tree exceeds one page")
    suffix = ".toml" if kind == "trajectories" else "_homography.txt"
    return [
        r
        for r in rows
        if r["type"] == "file"
        and (
            r["path"].endswith(suffix)
            or (kind == "trajectories" and Path(r["path"]).name.startswith("intrinsics-"))
        )
    ]


def pack(name, rows, folder, out):
    path = out / (name + ".zip")
    with zipfile.ZipFile(path.with_suffix(".tmp"), "w", allowZip64=True) as archive:
        for row in sorted(rows, key=lambda r: r["id"]):
            member = row["id"] + ".npz"
            archive.writestr(zipfile.ZipInfo(member), (folder / member).read_bytes())
            row["pack"] = path.name
    path.with_suffix(".tmp").replace(path)
    print(name, len(rows), "recordings", sum(r["observations"] for r in rows), "observations", flush=True)
    return dict(name=path.name, bytes=path.stat().st_size, sha256=sha(path))


def original_sources(out, cache, rows, checkout):
    """Keep verbatim annotations, annotation metadata, calibration files and native YAML."""
    path = out / "navigation-originals.zip"
    with zipfile.ZipFile(path.with_suffix(".tmp"), "w", allowZip64=True) as archive:

        def add(name, data):
            archive.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)

        for r in sorted(rows, key=lambda r: r["path"]):
            source, _ = acme_file(cache, r)
            add(r["path"], source.read_bytes())
        for family in FAMILIES:
            name = f"navground_examples_yaml/experiment/{family}.yaml"
            add(name, subprocess.check_output(["git", "-C", str(checkout), "show", f"{NAV_REV}:{name}"]))
        licenses = Path(__file__).resolve().parents[1] / "licenses"
        for name in ("ACME-CC-BY-4.0.txt", "navground-MIT.txt"):
            add(name, (licenses / name).read_bytes())
        add(
            "SOURCES.txt",
            (
                f"navground 0.7.0, Jerome Guzzi / IDSIA, MIT. https://github.com/idsia-robotics/navground/tree/{NAV_REV}\n"
                f"ACME Collaboration, CC BY 4.0. https://raoshashank.github.io/acme-socnav-dataset/\n"
                f"https://huggingface.co/datasets/{DATASET}/tree/{ACME_REV}/{BEV}\n"
            ).encode(),
        )
    path.with_suffix(".tmp").replace(path)
    return dict(name=path.name, bytes=path.stat().st_size, sha256=sha(path))


def resolve_same_views(entries, out, cache):
    """Alternative edits of three NUS videos share a pixel plane with a calibrated file."""
    peers = {
        "apr_02_terrace_3_4_cam_02_trimmed_old": "apr_02_terrace_3_4_cam_02_trimmed",
        "deck_new_6_cam_02_trimmed": "apr_10_deck_new_6_cam_02_trimmed",
        "may_02_utown_new_9_cam_01_trimmed_old": "may_02_utown_new_9_cam_01_trimmed",
    }
    by_id = {r["id"]: r for r in entries}
    for edit, original in peers.items():
        alt, donor = (by_id["acme-nus-" + name] for name in (edit, original))
        if alt["units"] == "m":
            continue
        if not donor["homography_path"]:
            raise ValueError(f"{original}: missing donor calibration")

        # Compare whole raw participant tracks before assigning a calibration.
        def witnesses(row):
            with (cache / row["source_path"]).open("rb") as stream:
                data = tomllib.load(stream)
            result = {}
            for name, item in data.items():
                if not isinstance(item, dict) or len(item.get("trajectories", [])) < 8:
                    continue
                xy = np.asarray(item["trajectories"], dtype="<f8").reshape(-1, 2)
                result[name] = (item["traj_start"], len(xy), hashlib.sha256(xy.tobytes()).digest())
            return result

        a, b = witnesses(alt), witnesses(donor)
        matches = [v for k, v in a.items() if b.get(k) == v]
        if len(matches) < 100:
            raise ValueError(f"{edit}: insufficient matching participant histories")
        hfile = cache / donor["homography_path"]
        if sha(hfile) != donor["homography_sha256"]:
            raise ValueError(f"{edit}: donor checksum mismatch")
        h = np.loadtxt(hfile).reshape(3, 3)
        with (
            zipfile.ZipFile(out / alt["pack"]) as archive,
            np.load(io.BytesIO(archive.read(alt["id"] + ".npz")), allow_pickle=False) as arrays,
        ):
            xy = arrays["xy"]
            world = xy @ h[:, :2].T + h[:, 2]
            if not np.isfinite(world[:, :2] / world[:, 2:]).all():
                raise ValueError(f"{edit}: inherited calibration has unprojectable observations")
        alt.update(
            units="m",
            same_view_as=donor["id"],
            shared_homography=h.tolist(),
            homography_path=donor["homography_path"],
            homography_sha256=donor["homography_sha256"],
            identical_tracks=len(matches),
            identical_observations=sum(v[1] for v in matches),
        )


def main():
    # Spawned workers inherit thread limits before importing their numerical libraries.
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--navground", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="directory for release packs and the catalogue")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if (
        version("navground") != "0.7.0"
        or subprocess.check_output(
            ["git", "-C", str(args.navground), "rev-parse", "HEAD"], text=True
        ).strip()
        != NAV_REV
    ):
        p.error("use navground 0.7.0 and the pinned source checkout")
    args.out.mkdir(parents=True, exist_ok=True)
    files = subprocess.check_output(
        [
            "git",
            "-C",
            str(args.navground),
            "ls-tree",
            "--name-only",
            f"{NAV_REV}:navground_examples_yaml/experiment",
        ],
        text=True,
    ).splitlines()
    if {Path(f).stem for f in files if f.endswith(".yaml")} != set(FAMILIES):
        raise ValueError("unaccounted native experiment configuration")
    cache = args.cache / ("acme-" + ACME_REV)
    entries, packs = [], []
    with (
        tempfile.TemporaryDirectory(dir=args.out) as temp,
        ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool,
    ):
        folder = Path(temp)

        def finish(name, jobs, worker, chunksize=1):
            cachefile = args.out / (name + ".index.json")
            archive = args.out / (name + ".zip")
            if cachefile.exists() and archive.exists():
                saved = json.loads(cachefile.read_text(encoding="utf-8"))
                if saved["signature"] == signature and saved["pack"]["sha256"] == sha(archive):
                    packs.append(saved["pack"])
                    entries.extend(saved["rows"])
                    return
            rows = list(pool.map(worker, jobs, chunksize=chunksize))
            bundle = pack(name, rows, folder, args.out)
            cachefile.write_text(
                json.dumps(dict(signature=signature, pack=bundle, rows=rows)), encoding="utf-8"
            )
            packs.append(bundle)
            entries.extend(rows)

        signature = sha(Path(__file__)) + NAV_REV + ACME_REV
        for ix, family in enumerate(FAMILIES):
            source = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(args.navground),
                    "show",
                    f"{NAV_REV}:navground_examples_yaml/experiment/{family}.yaml",
                ]
            )
            seeds = [("dev", i) for i in range(32)] + [("heldout", i) for i in range(1000, 1256)]
            jobs = [(folder, family, source, 10000 * ix + i, split) for split, i in seeds]
            finish("navground-" + family, jobs, make_world, 4)
        published = source_files(cache, "trajectories")
        tracks = [r for r in published if r["path"].endswith(".toml")]
        intrinsics = {Path(r["path"]).parent.name: r for r in published if r not in tracks}
        homographies = source_files(cache, "homographies")
        maps = {
            r["path"].removeprefix(BEV + "/homographies/").removesuffix("_homography.txt"): r
            for r in homographies
        }
        if {Path(r["path"]).parent.name for r in tracks} != set(SITES):
            raise ValueError("unaccounted ACME site")
        for site in SITES:
            views = [r for r in tracks if Path(r["path"]).parent.name == site]
            jobs = [
                (folder, cache, site, r, maps.get(f"{site}/{Path(r['path']).stem}"), intrinsics.get(site))
                for r in views
            ]
            finish("acme-" + site, jobs, make_view)
    resolve_same_views(entries, args.out, cache)
    catalogue = dict(
        format="full-navigation-v1",
        release=TAG,
        repository="ArseniyKoz/planning2026_project",
        sources=dict(navground=NAV_REV, acme=ACME_REV),
        packs=packs,
        recordings=entries,
        originals=original_sources(args.out, cache, published + homographies, args.navground),
    )
    data = json.dumps(catalogue, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    (args.out / "navigation-full.json.gz").write_bytes(gzip.compress(data, mtime=0))
    print("complete", len(entries), "recordings", flush=True)


if __name__ == "__main__":
    main()
