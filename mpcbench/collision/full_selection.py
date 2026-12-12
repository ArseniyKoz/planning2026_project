"""Plan a full navigation run, including filters that need the native timeline."""

from collections import Counter, defaultdict

from ..report import write_json
from .full_report import coverage
from .recordings import Recording, file_hash, verify_originals, verify_pack_inventory


def check_frame_bounds(rows, maps, frame):
    if frame is None:
        return
    metric = [r for r in rows if r["units"] == "m" or r["id"] in maps]
    if not metric:
        raise ValueError(f"--frame {frame} needs a metric recording. Select a metric view or supply --calibrations.")
    if any(r["first"] <= frame < r["last"] for r in metric):
        return
    bounds = []
    for row in metric[:3]:
        first, last = row["first"], row["last"]
        starts = f"possible starts {first}..{last - 1}" if first < last else "single observation"
        bounds.append(f"{row['id']} {first}..{last} ({starts})")
    raise ValueError(
        f"--frame {frame} cannot start a decision in the selected recordings. "
        f"Observation bounds: {', '.join(bounds)}. Use --scenario ID --list-egos for exact decision ranges."
    )


def needs_timeline(row, maps, ego, frame):
    """Unfiltered published metric counts are already in the catalogue."""
    return (
        row["id"] in maps
        or ego is not None
        or (frame is not None and row["units"] == "m" and row["first"] <= frame < row["last"])
    )


def list_egos(rows, maps, directory, ego, frame):
    """List actual decision ranges and isolated observations without running a controller."""
    for row in rows:
        record = Recording.load(row, directory, maps.get(row["id"]))
        print(f"{row['id']}  observation frames {row['first']}..{row['last']}")
        print(f"{'ego':20} {'observations':>12}  usable decision starts (inclusive)")
        displayed = 0
        for name, count in zip(record.ids, record.observation_counts, strict=True):
            if ego is not None and name != ego:
                continue
            spans = record.by_actor[name]
            intervals = [(s.start, s.last - 1) for s in spans if s.start < s.last]
            if frame is not None and not (record.metric and any(lo <= frame <= hi for lo, hi in intervals)):
                continue
            if not record.metric:
                detail = "missing metric calibration"
            elif intervals:
                detail = ", ".join(f"{lo}..{hi}" for lo, hi in intervals)
            else:
                detail = "no consecutive observations" if count else "no observations"
            single = [str(s.start) for s in spans if s.start == s.last]
            if single:
                detail += f"  | isolated observation frames: {', '.join(single)}"
            print(f"{name:20} {int(count):>12}  {detail}")
            displayed += 1
        if not displayed:
            print("No matching participant. Omit --ego and --frame to see every participant in this recording.")


def _count_transitions(record, ego, frame):
    if not record.metric:
        return 0, None
    segments = record.segments if ego is None else record.by_actor.get(ego, ())
    if frame is None:
        return sum(s.last - s.start for s in segments), None
    decisions = sum(s.start <= frame < s.last for s in segments)
    if decisions:
        return decisions, None
    nearest = min(
        (s for s in segments if s.start < s.last),
        key=lambda s: max(s.start - frame, frame - (s.last - 1), 0),
        default=None,
    )
    return 0, nearest


def plan_schedule(rows, maps, directory, ego, frame, config, methods):
    families = defaultdict(Counter)
    found_ego = False
    ego_examples, frame_examples = [], []
    for row in rows:
        metric = row["units"] == "m" or row["id"] in maps
        decisions = row["intervals"] if metric and frame is None else 0
        if needs_timeline(row, maps, ego, frame):
            record = Recording.load(row, directory, maps.get(row["id"]))
            decisions, nearest = _count_transitions(record, ego, frame)
            if nearest is not None and len(frame_examples) < 3:
                frame_examples.append(f"{row['id']} / {nearest.name} {nearest.start}..{nearest.last - 1}")
            if ego is not None:
                found_ego |= ego in record.by_actor
                if len(ego_examples) < 3 and record.ids:
                    ego_examples.append(f"{row['id']}: {', '.join(record.ids[:5])}")
        families[row["source"], row["family"]].update(
            recordings=1, metric=int(metric), native_observations=row["observations"], decisions=decisions,
        )

    if ego is not None and not found_ego:
        examples = ", ".join(ego_examples) or "no participant IDs"
        raise ValueError(
            f"--ego {ego!r} is absent from the selected recordings. Available IDs include {examples}. "
            "Use --scenario ID --list-egos to show all participants."
        )
    total = sum(group["decisions"] for group in families.values())
    if frame is not None and not total:
        hint = ", ".join(frame_examples) or "no consecutive metric observations for this selection"
        raise ValueError(f"--frame {frame} needs a consecutive observation of the selected ego. Usable decision frames: {hint}.")
    calls = total * len(methods) * config.repeat
    schedule = {
        "replay_trials": calls if config.mode in ("replay", "both") else 0,
        "closed_loop_max_trials": calls if config.mode in ("closed-loop", "both") else 0,
    }
    return families, schedule


def print_schedule(families, schedule, methods, repeat):
    print("source/family                   recordings  metric   observations  replay decisions per method/repeat")
    total = Counter()
    for group in families.values():
        total.update(group)
    groups = [("/".join(name), values) for name, values in sorted(families.items())]
    for name, c in [*groups, ("TOTAL", total)]:
        print(f"{name:30} {c['recordings']:>8} {c['metric']:>7} {c['native_observations']:>14} {c['decisions']:>16}")
    print(f"Selected methods ({len(methods)}): {', '.join(methods)}. Reference: full-soc. Repeats: {repeat}.")
    print(f"Planned replay calls: {schedule['replay_trials']}")
    print(f"Closed-loop calls (upper bound): {schedule['closed_loop_max_trials']}")


def report_preparation(catalog, catalog_path, rows, maps, directory, out, *, audit, originals):
    inspected = {}
    verified_originals = None
    if audit:
        verify_pack_inventory(catalog, rows, directory)
        if originals:
            verified_originals = verify_originals(catalog, directory)
        for row in rows:
            inspected[row["id"]] = Recording.load(row, directory, maps.get(row["id"])).coverage()
    tracks = sum(row["tracks"] for row in rows)
    observations = sum(row["observations"] for row in rows)
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)
        coverage(rows, maps, out / "coverage.csv", inspected)
        write_json(
            out / "manifest.json",
            dict(
                state="complete", operation="audit" if audit else "prepare",
                suite_sha256=file_hash(catalog_path), verified_original_files=verified_originals,
                sources=catalog["sources"], recordings=len(rows), tracks=tracks, observations=observations,
                calibrations={k: v.tolist() for k, v in maps.items()},
            ),
        )
    metric = sum(r["units"] == "m" or r["id"] in maps for r in rows)
    if not audit:
        packs = len({r["pack"] for r in rows}) + int(originals)
        print(f"Verified release archives: {packs}")
    detail = "Audited" if audit else "Catalogue selection"
    print(f"{detail} (recordings: {len(rows)}, participant tracks: {tracks}, observations: {observations})")
    print(f"Recordings with metric calibration: {metric}. Cache: {directory.resolve()}")
    if out is not None:
        print(f"Results: {out.resolve()}")
