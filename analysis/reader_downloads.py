"""Build the reader downloads without local research paths or internal column names."""
import csv
import json
import re
from pathlib import Path

DIST = Path(__file__).resolve().parents[1] / "artifacts"
LOCAL_FIELDS = {"source", "source_raw", "source_luna", "source_below_data_runs", "run_files"}


def loop_names(name):
    return re.sub(r"(?<![a-z])pass(?:es)?(?![a-z])",
                  lambda m: "loops" if m[0] == "passes" else "loop", name)


def export():
    output = DIST / "downloads"
    output.mkdir(exist_ok=True)
    filenames = {p.name for p in output.iterdir() if p.suffix in (".csv", ".json")}
    for name in sorted(filenames):
        source = DIST / "data" / ("pass-norms.csv" if name == "loop-norms.csv" else name)
        if not source.exists():  # written directly by its own analysis script
            continue
        if name.endswith(".json"):
            data = json.loads(source.read_text())
            for model in data.values():
                model.pop("source_files", None)
            (output / name).write_text(json.dumps(data, separators=(",", ":")) + "\n")
            continue
        with source.open(newline="") as src, (output / name).open("w", newline="") as dest:
            reader = csv.DictReader(src)
            columns = [column for column in reader.fieldnames if column not in LOCAL_FIELDS]
            writer = csv.writer(dest, lineterminator="\n")
            writer.writerow([loop_names(column) for column in columns])
            for row in reader:
                writer.writerow([loop_names(row[c]) if c in {"intervention_scope","unit_type"} else row[c]
                                 for c in columns])


if __name__ == "__main__":
    export()
