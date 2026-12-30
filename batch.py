"""Execute each existing scientific notebook in a fresh Python process for each event."""
import os
import sys
import subprocess
import pandas as pd


from selection import MANIFEST, ROOT

TARGETS = ["target_ndvi_may_0", "target_ndvi_may_plus_2y", "target_ndvi_may_plus_4y"]


def handoff_files(fire_id):
    """The two tables notebook 03 publishes for one fire."""
    folder = ROOT / "data/processed/tables" / fire_id
    return folder / "predictors.csv", folder / "may_targets.csv"


def usable_cells(fire_id):
    """Number of analysis cells that have all three May targets (0 if the tables are missing)."""
    predictors, targets = handoff_files(fire_id)
    if not (predictors.is_file() and targets.is_file()):
        return 0
    frame = pd.read_csv(targets)
    if not set(TARGETS).issubset(frame.columns):
        return 0
    return int(frame[TARGETS].notna().all(axis=1).sum())


def run_events(manifest, *, target=None, min_cells=5, skip_complete=False, status_path=None):
    """Run collection and preprocessing for each selected fire and return a status report.

    With the defaults every row is processed, as before. `skip_complete=True` keeps fires whose
    tables already exist (they are not rerun, so their files are not rewritten). With `target`,
    fires are processed in manifest order until `target` fires have at least `min_cells`
    analysis cells with all three May targets; the remaining rows are marked "not_needed".
    """
    if manifest.empty:
        raise ValueError("No EFFIS events met the selection criteria.")
    report = manifest[["id", "fire_id"]].copy()
    report["status"] = "pending"
    report["stage"] = ""
    report["error"] = ""
    report["usable_cells"] = pd.NA
    path = status_path or MANIFEST.with_name("batch_status.csv")

    def save():
        # Write to a temporary file first so readers never see a partially written CSV.
        temp = path.with_suffix(".tmp")
        report.to_csv(temp, index=False)
        temp.replace(path)

    def enough():
        cells = pd.to_numeric(report["usable_cells"], errors="coerce")
        done = report["status"].isin(["complete", "complete_existing"]) & cells.ge(min_cells)
        return target is not None and int(done.sum()) >= target

    save()
    stages = [
        ("collection", ROOT / "data_collection/02_data_collection_complete.ipynb"),
        ("preprocessing", ROOT / "data_preprocessing/03_data_preprocessing_complete.ipynb"),
    ]
    for index, row in manifest.iterrows():
        if enough():
            report.loc[index, "status"] = "not_needed"
            save()
            continue
        if skip_complete and all(p.is_file() for p in handoff_files(row.fire_id)):
            report.loc[index, ["status", "usable_cells"]] = ["complete_existing", usable_cells(row.fire_id)]
            print(row.fire_id, "already processed; reused", flush=True)
            save()
            continue
        # Pass the current fire's ID and name to the worker and disable interactive plotting.
        env = dict(os.environ, WILDFIRE_EVENT=str(row.id), WILDFIRE_NAME=row.fire_id, MPLBACKEND="Agg")
        for stage, notebook in stages:
            print(row.fire_id, stage, flush=True)
            report.loc[index, ["stage", "status"]] = [stage, "running"]
            save()
            try:
                log = ROOT / "data/metadata" / row.fire_id / f"{stage}.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                # Run this notebook in a fresh Python process and capture its output and errors in the stage log.
                with log.open("w", buffering=1) as output:
                    subprocess.run([sys.executable, "-u", str(ROOT / "worker.py"), str(notebook)],
                                   cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT,
                                   check=True)
            except Exception as exc:
                report.loc[index, ["status", "error"]] = ["failed", f"{exc}. See {log}"]
                print(f"{row.fire_id}: {stage} failed. See {path.name}.", flush=True)
                # Skip the remaining stages for this fire and continue with the next fire.
                break
        else:
            # The stage loop finished without a break, so all stages succeeded for this fire.
            report.loc[index, ["status", "usable_cells"]] = ["complete", usable_cells(row.fire_id)]
        save()
    return report
