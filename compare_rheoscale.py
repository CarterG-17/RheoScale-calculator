"""Freeze and compare local RheoScale cases. Run with a Python that has RheoScale's dependencies."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

import matplotlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "Rheoscale_analysis"
REFERENCE = "7bf63ccd248b6c49efe22525211e890e6b124eef"
TOLERANCE = 1e-12
NUMERIC = {
    "neutral_score", "toggle_score", "enhancing_score", "rheostat_score",
    "weighted_rheostat_score", "average", "st_dev", "WT_val", "WT_error",
    "min_val", "max_val", "_true_min", "_true_max", "error_val", "neutral_binsize",
}


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment():
    return dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                matplotlib=matplotlib.__version__)


def snapshot(checkout, replay, source, destination):
    sys.path.insert(0, str(checkout))
    from rheoscale.config import RheoscaleConfig
    from rheoscale.rheoscale_runner import RheoscaleRunner

    settings = read_json(replay)
    scratch = destination.parent / "runner_output"
    run_output = (scratch / f'{settings["protein_name"]}_Rheoscale').resolve()
    if run_output.parent != scratch.resolve():
        raise ValueError("Replay protein_name must produce a single output folder")
    run_output.mkdir(parents=True)
    settings.update(input_file_name=str(source), output_dir=str(scratch),
                    output_histogram_plots=False)
    config = RheoscaleConfig(**settings)
    runner = RheoscaleRunner(config)
    results = runner.run()
    positions = {}
    for row in results.to_dict("records"):
        position = row.pop("position")
        if pd.isna(position) or str(position) in positions:
            raise ValueError(f"Missing or duplicate output position {position!r}")
        histogram = row.pop("histogram")
        values = {key: None if pd.isna(value) else value for key, value in row.items()}
        values.update(counts=histogram.counts.tolist(), bin_edges=histogram.bin_edges.tolist(),
                      weights=None if histogram.weights is None else histogram.weights.tolist())
        positions[str(position)] = values
    expected_positions = set(pd.read_csv(source, dtype={config.columns["position"]: str})[
        config.columns["position"]].dropna()) - {config.WT_name or "WT"}
    if expected_positions != set(positions):
        raise ValueError("Result positions differ from the non-WT input positions")
    settings = asdict(runner.running_config)
    for key in ("input_file_name", "output_dir"):
        del settings[key]
    write_json(destination, dict(positions=positions, settings=settings))
    results.to_csv(destination.with_suffix(".csv"))
    shutil.rmtree(run_output.parent)


def run_snapshot(checkout, folder, output):
    subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), "_snapshot", str(checkout),
         str(folder / "replay_config.json"), str(folder / "input.csv"), str(output)],
        cwd=checkout, stdout=subprocess.PIPE, text=True, check=True,
    )


def freeze(run, case_name, now):
    if not case_name or Path(case_name).name != case_name or case_name in (".", ".."):
        raise ValueError("Case name must be a single folder name")
    run = run.resolve()
    audit = read_json(run / "audit.json")
    if audit["revision"] != REFERENCE:
        raise ValueError(f"Run audit must identify the pinned reference {REFERENCE}")
    if any(audit.get(key) != value for key, value in environment().items()):
        raise ValueError("Python or dependency versions differ from the original run")
    replay = read_json(run / "replay_config.json")
    source = ROOT / replay["input_file_name"]
    if digest(source) != audit["input_sha256"]:
        raise ValueError("Input hash differs from the original run")
    baselines = LOCAL / "frozen_baselines"
    baselines.mkdir(parents=True, exist_ok=True)
    case = baselines / case_name
    if case.exists():
        raise FileExistsError(f"Frozen case already exists: {case}")
    with tempfile.TemporaryDirectory(prefix="freeze-", dir=LOCAL) as temporary:
        work = Path(temporary)
        checkout = work / "reference"
        checkout.mkdir()
        with zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", REFERENCE))) as archive:
            archive.extractall(checkout)
        staged = work / "case"
        staged.mkdir()
        for name in ("replay_config.json", "supplied_running_config.json", "audit.json"):
            if (run / name).is_file():
                shutil.copyfile(run / name, staged / name)
        shutil.copyfile(source, staged / "input.csv")
        expected = staged / "expected.json"
        run_snapshot(checkout, staged, expected)
        original_scores = run / f'{replay["protein_name"]}_raw_data.csv'
        if expected.with_suffix(".csv").read_text(encoding="utf-8") != original_scores.read_text(encoding="utf-8"):
            raise ValueError("Pinned reference replay differs from the original run's exported scores")
        expected.with_suffix(".csv").unlink()
        files = ("input.csv", "replay_config.json", "expected.json")
        write_json(staged / "manifest.json", dict(
            frozen_at_utc=now.isoformat(), reference_revision=REFERENCE,
            source_run=str(run), environment=environment(), command=sys.argv,
            sha256={name: digest(staged / name) for name in files},
        ))
        staged.rename(case)
    print(f"Frozen {case_name} at {now.isoformat()} (UTC)")
    print(case)


def differences(case, old, new):
    changes = []
    maximum = {}

    def record(position, field, before, after, delta=None):
        failed = delta is None or abs(delta) > TOLERANCE
        changes.append((case, position, field, before, after, delta, failed))

    def compare_fields(position, before, after):
        for field in sorted(before.keys() | after.keys()):
            if field not in before or field not in after:
                record(position, field, before.get(field, "<absent>"), after.get(field, "<absent>"))
                continue
            left, right = before[field], after[field]
            if field == "bin_edges" and isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
                parts = [(f"bin_edges[{index}]", a, b) for index, (a, b) in enumerate(zip(left, right))]
            elif field in NUMERIC:
                parts = [(field, left, right)]
            else:
                if left != right or type(left) is not type(right):
                    record(position, field, left, right)
                continue
            for label, a, b in parts:
                if type(a) in (int, float) and type(b) in (int, float) and math.isfinite(a) and math.isfinite(b):
                    delta = b - a
                    maximum[label] = max(maximum.get(label, 0), abs(delta))
                    if delta:
                        record(position, label, a, b, delta)
                elif a != b or type(a) is not type(b):
                    record(position, label, a, b)

    compare_fields("", old["settings"], new["settings"])
    before, after = old["positions"], new["positions"]
    for position in sorted(before.keys() | after.keys()):
        if position not in before or position not in after:
            record(position, "position", position if position in before else "<absent>",
                   position if position in after else "<absent>")
        else:
            compare_fields(position, before[position], after[position])
    return changes, maximum


def compare(now, preview):
    baselines = LOCAL / "frozen_baselines"
    cases = sorted(path for path in baselines.glob("*") if path.is_dir())
    if not cases:
        raise ValueError(f"No frozen dataset folders found in {baselines}")
    reports = LOCAL / "comparison_reports"
    reports.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=now.strftime("%Y%m%dT%H%M%S.%fZ-"), dir=reports))
    audit = dict(compared_at_utc=now.isoformat(), command=sys.argv,
                 candidate_revision=git("rev-parse", "HEAD").decode().strip(),
                 working_tree_status=git("status", "--short").decode().splitlines(),
                 environment=environment(), absolute_tolerance=TOLERANCE, relative_tolerance=0,
                 cases={})
    all_changes = []
    failed = False
    print(f"Comparison started {now.isoformat()} (UTC)")
    for case in cases:
        detail = audit["cases"][case.name] = {}
        try:
            manifest = read_json(case / "manifest.json")
            detail.update(reference_revision=manifest["reference_revision"],
                          frozen_at_utc=manifest["frozen_at_utc"], sha256=manifest["sha256"])
            for name in ("input.csv", "replay_config.json", "expected.json"):
                if digest(case / name) != manifest["sha256"][name]:
                    raise ValueError(f"Frozen file hash changed: {name}")
            if manifest["environment"] != audit["environment"]:
                raise ValueError("Python or dependency versions differ from the frozen run")
            old = read_json(case / "expected.json")
            with tempfile.TemporaryDirectory(dir=output) as temp:
                candidate = Path(temp) / "candidate.json"
                run_snapshot(ROOT, case, candidate)
                new = read_json(candidate)
            changes, maximum = differences(case.name, old, new)
            failures = sum(change[-1] for change in changes)
            detail.update(failing_differences=failures, all_differences=len(changes),
                          maximum_absolute_deltas=maximum, frozen_positions=len(old["positions"]),
                          candidate_positions=len(new["positions"]))
            all_changes.extend(changes)
            failed |= bool(failures)
            print(f"{case.name}: {len(new['positions'])} positions, {failures} failing differences, "
                  f"{len(changes) - failures} within tolerance, max numeric delta {max(maximum.values(), default=0):.3g}")
        except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
            detail["error"] = str(error)
            failed = True
            print(f"{case.name}: ERROR {error}")
    ordered = sorted(all_changes, key=lambda row: (not row[-1], row[2] != "assignment"))
    for case, pos, field, before, after, delta, failure in ordered[:preview]:
        label = f"position {pos}" if pos else "settings"
        print(f"  {case} {label} {field}: {before!r} -> {after!r}")
    if len(ordered) > preview:
        print(f"  {len(ordered) - preview} more differences in differences.csv")
    with (output / "differences.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("dataset", "position", "field", "frozen", "candidate", "delta", "fails"))
        for case, position, field, before, after, delta, failure in ordered:
            writer.writerow((case, position, field, json.dumps(before), json.dumps(after), delta, failure))
    write_json(output / "audit.json", audit)
    print(f"{'FAIL' if failed else 'PASS'} | Reports: {output}")
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    freeze_args = actions.add_parser("freeze", help="Freeze and verify an existing pinned reference run")
    freeze_args.add_argument("run", type=Path)
    freeze_args.add_argument("case")
    compare_args = actions.add_parser("compare", help="Compare the checkout against all frozen cases")
    compare_args.add_argument("--preview", type=int, default=8, help="Maximum terminal detail rows")
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    try:
        if args.action == "freeze":
            freeze(args.run, args.case, now)
            return 0
        if args.preview < 0:
            parser.error("--preview must be nonnegative")
        return compare(now, args.preview)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"{now.isoformat()} (UTC) {args.action} failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_snapshot":
        snapshot(*(Path(value) for value in sys.argv[2:]))
    else:
        raise SystemExit(main())
