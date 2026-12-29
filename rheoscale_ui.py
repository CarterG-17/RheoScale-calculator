"""Serve the local RheoScale comparison interface."""

import argparse
import csv
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
import json
from pathlib import Path
import subprocess
import tempfile
from threading import Lock
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from compare_rheoscale import LOCAL, ROOT, digest, read_json, run_snapshot, write_json
from rheoscale.config import RheoscaleConfig


PAGE = ROOT / "ui" / "index.html"
PLPRO = LOCAL / "frozen_baselines" / "PLpro_activity"
MAX_REQUEST = 32 * 1024 * 1024
PLOT_LOCK = Lock()
EDITABLE_FIELDS = {
    "protein_name", "log_scale", "WT_name", "WT_val", "WT_error",
    "min_val", "max_val", "error_val", "number_of_bins", "dead_extremum",
    "neutral_binsize", "even_bins", "columns",
}
DEFAULT_COLUMNS = RheoscaleConfig(protein_name="Uploaded dataset").columns


def load_plpro():
    manifest = read_json(PLPRO / "manifest.json")
    for name in ("input.csv", "replay_config.json", "expected.json"):
        if digest(PLPRO / name) != manifest["sha256"][name]:
            raise ValueError(f"Frozen PLpro file hash changed: {name}")
    return {
        "config": read_json(PLPRO / "replay_config.json"),
        "baseline": read_json(PLPRO / "expected.json"),
    }


def prepare_upload(source, columns):
    if not isinstance(columns, dict) or set(columns) != set(DEFAULT_COLUMNS):
        raise ValueError("Map the Position, Substitution, Value, and Error CSV columns.")
    required = set(columns.values())
    stream = StringIO(source.removeprefix("\ufeff"), newline="")
    headers = {}
    try:
        for delimiter in (",", "\t"):
            stream.seek(0)
            fields = next((row for row in csv.reader(stream, delimiter=delimiter) if row), [])
            headers[delimiter] = set(fields)
        delimiter = max(headers, key=lambda value: (len(required & headers[value]), len(headers[value])))
        missing = required - headers[delimiter]
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}. Check CSV column mapping.")
        if delimiter == ",":
            return source.encode("utf-8")
        stream.seek(0)
        output = StringIO(newline="")
        csv.writer(output).writerows(csv.reader(stream, delimiter=delimiter, strict=True))
        return output.getvalue().encode("utf-8")
    except csv.Error as error:
        raise ValueError(f"Unable to read the uploaded table: {error}") from error


def analyze(request):
    source = request.get("csv")
    if request.get("frozen") is True:
        baseline = load_plpro()
        source_bytes = (PLPRO / "input.csv").read_bytes()
        config = baseline["config"]
    elif isinstance(source, str) and source.strip():
        config = request.get("config") or {"protein_name": "Uploaded dataset"}
        if not isinstance(config, dict):
            raise ValueError("The replay JSON must be a configuration object.")
    else:
        raise ValueError("Upload a CSV or load the frozen PLpro dataset.")

    edits = request.get("edits", {})
    if not isinstance(edits, dict) or edits.keys() - EDITABLE_FIELDS:
        raise ValueError("Expected supported analysis settings.")
    config = {**config, **edits}
    omitted = 0
    if request.get("frozen") is not True:
        columns = config.get("columns", DEFAULT_COLUMNS)
        source_bytes = prepare_upload(source, columns)
        table = pd.read_csv(BytesIO(source_bytes), dtype=str).dropna(how="all")
        missing = table[columns["value"]].isna()
        omitted = int(missing.sum())
        if omitted:
            if request.get("exclude_missing_values") is not True:
                raise ValueError(
                    f"{omitted} rows have no functional value. Fill them in or select "
                    "Exclude rows with missing functional values."
                )
            table = table.loc[~missing]
            source_bytes = table.to_csv(index=False).encode("utf-8")
        positions = table[columns["position"]]
        if positions.isna().any():
            raise ValueError("Each measurement needs a position identifier.")
        if not positions.ne(config.get("WT_name") or "WT").any():
            raise ValueError("The upload contains no measured positions after excluding WT.")
        # A saved run's count belongs to its source dataset.
        config["number_of_positions"] = None
    for field in ("number_of_bins", "error_val"):
        if field in request:
            config[field] = request[field]
    bins = config.get("number_of_bins")
    error = config.get("error_val")
    if bins is not None and (type(bins) is not int or not 2 <= bins <= 20):
        raise ValueError("Bins must be a whole number from 2 to 20.")
    if error is not None and (type(error) not in (int, float) or not 0 <= error < float("inf")):
        raise ValueError("The error override must be a finite, nonnegative number.")

    LOCAL.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ui-run-", dir=LOCAL) as temporary:
        folder = Path(temporary)
        (folder / "input.csv").write_bytes(source_bytes)
        write_json(folder / "replay_config.json", config)
        output = folder / "result.json"
        try:
            run_snapshot(ROOT, folder, output)
        except subprocess.CalledProcessError as failure:
            raise ValueError("RheoScale could not run. See the server terminal for details.") from failure
        result = read_json(output)
        if omitted:
            result["excluded_missing_values"] = omitted
        return result


def position_plot(request):
    import matplotlib
    from rheoscale.data_structures import HistogramData

    row, config = request["row"], request["settings"]
    label = row["assignment"]
    if not label:
        raise ValueError("RheoScale skips plots for unassigned positions.")
    histogram = HistogramData(np.array(row["counts"]), np.array(row["bin_edges"]))
    if not 2 <= len(histogram.counts) <= 20 or len(histogram.bin_edges) != len(histogram.counts) + 1:
        raise ValueError("Invalid histogram data.")
    dead, far = config["min_val"], config["max_val"]
    if config["dead_extremum"] == "Max":
        dead, far = far, dead
    with PLOT_LOCK, tempfile.TemporaryDirectory() as tmp:
        matplotlib.use("Agg")
        from rheoscale.plotting_histograms import make_tuning_plot_one_pos, colors

        color = label[0].upper()
        if color not in colors:
            raise ValueError(f"RheoScale has no plot color for {label}.")
        # The renderer uses its title as the output filename.
        title = "Position histogram"
        make_tuning_plot_one_pos(
            histogram, config["dead_extremum"], config["WT_val"], dead, far,
            config["neutral_binsize"], tmp, true_max=config["_true_max"],
            position=str(request["position"]), pos_type=color, tle=title,
            is_even_bins=config["even_bins"],
        )
        return (Path(tmp) / f"{title}.png").read_bytes()


def export_run(archive, side, run, folder):
    from rheoscale.data_structures import HistogramData
    from rheoscale.io import write_outputs
    from rheoscale.schemas import POSITION_COLUMNS

    rows = []
    for position, values in run["positions"].items():
        histogram = HistogramData(
            np.asarray(values["counts"]), np.asarray(values["bin_edges"], dtype=float),
            np.asarray(values["weights"]),
        )
        rows.append({**values, "position": position, "histogram": histogram})
    if not rows:
        raise ValueError("Run the analysis before exporting.")
    # Use fixed file names and a private output directory for the native writer.
    settings = dict(run["settings"])
    settings.update(protein_name=side, input_file_name=None, output_dir=str(folder),
                    output_histogram_plots=False)
    output = folder / f"{side}_Rheoscale"
    output.mkdir()
    write_outputs(RheoscaleConfig(**settings), pd.DataFrame(rows, columns=POSITION_COLUMNS))
    # Preserve the actual run name and avoid embedding a temporary machine path.
    write_json(output / f"{side}_running_config.json", {
        **run["settings"], "input_file_name": None, "output_dir": "Rheoscale_analysis",
    })
    write_json(output / "dataset.json", {
        "dataset": run.get("datasetName"), "positions": len(rows),
        "excluded_missing_values": run.get("excluded_missing_values", 0),
    })
    for path in output.rglob("*"):
        if path.is_file():
            archive.write(path, f"{side}/{path.relative_to(output).as_posix()}")


def export_comparison(archive, reference, comparison):
    before, after = reference["positions"], comparison["positions"]
    counts = [Counter(row["assignment"] or "No assignment" for row in data.values())
              for data in (before, after)]
    shared = before.keys() & after.keys()
    changed = sum(before[pos]["assignment"] != after[pos]["assignment"] for pos in shared)
    stats = StringIO(newline="")
    writer = csv.writer(stats)
    writer.writerow(["assignment", "reference_count", "comparison_count", "count_change",
                     "reference_percent", "comparison_percent", "percentage_point_change",
                     "shared_positions", "reference_only", "comparison_only", "assignment_changes"])
    for label in sorted(counts[0].keys() | counts[1].keys()):
        left, right = counts[0][label], counts[1][label]
        left_pct, right_pct = 100 * left / len(before), 100 * right / len(after)
        writer.writerow([label, left, right, right - left, left_pct, right_pct, right_pct - left_pct,
                         len(shared), len(before) - len(shared), len(after) - len(shared), changed])
    archive.writestr("comparison_stats.csv", stats.getvalue())

    scores = ["neutral_score", "toggle_score", "enhancing_score", "rheostat_score",
              "weighted_rheostat_score", "average", "st_dev"]
    details = StringIO(newline="")
    writer = csv.writer(details)
    writer.writerow(["position", "reference_assignment", "comparison_assignment", "transition",
                     *[f"{field}_{suffix}" for field in scores for suffix in ("reference", "comparison", "delta")]])
    for pos in dict.fromkeys([*before, *after]):
        left, right = before.get(pos, {}), after.get(pos, {})
        old = left.get("assignment") or "No assignment"
        new = right.get("assignment") or "No assignment"
        if pos in shared:
            transition = "Unchanged" if old == new else f"{old} -> {new}"
        else:
            transition = "Reference only" if left else "Comparison only"
        row = [pos, old if left else "", new if right else "", transition]
        for field in scores:
            a, b = left.get(field), right.get(field)
            row.extend([a, b, b - a if a is not None and b is not None else None])
        writer.writerow(row)
    archive.writestr("position_comparison.csv", details.getvalue())


def export_zip(request):
    import matplotlib

    reference = request["reference"]
    comparison = request.get("comparison")
    buffer = BytesIO()
    with PLOT_LOCK, tempfile.TemporaryDirectory() as temporary, ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        matplotlib.use("Agg")
        export_run(archive, "reference", reference, Path(temporary))
        if comparison is not None:
            export_run(archive, "comparison", comparison, Path(temporary))
            export_comparison(archive, reference, comparison)
    return buffer.getvalue()


class Handler(BaseHTTPRequestHandler):
    def send_content(self, status, content, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, data, status=200):
        self.send_content(status, json.dumps(data, allow_nan=False).encode("utf-8"), "application/json")

    def do_GET(self):
        if self.path == "/":
            self.send_content(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/plpro":
            try:
                self.send_json(load_plpro())
            except (OSError, ValueError, KeyError) as error:
                self.send_json({"error": str(error)}, 400)
        elif self.path == "/api/colors":
            with PLOT_LOCK:
                import matplotlib
                matplotlib.use("Agg")
                from rheoscale.plotting_histograms import colors

                self.send_json(colors)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path not in ("/api/run", "/api/plot", "/api/export"):
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_error(415)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_REQUEST:
                self.send_error(413)
                return
            request = json.loads(self.rfile.read(size))
            if not isinstance(request, dict):
                raise ValueError("Expected a JSON object.")
            if self.path == "/api/plot":
                self.send_content(200, position_plot(request), "image/png")
            elif self.path == "/api/export":
                self.send_content(200, export_zip(request), "application/zip")
            else:
                self.send_json(analyze(request))
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            self.send_json({"error": str(error)}, 400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"RheoScale UI: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
