"""Execute each existing scientific notebook in a fresh Python process for each event."""
import os
import sys
import subprocess
import pandas as pd


from selection import MANIFEST, ROOT


def run_events(manifest):
    """Run collection and preprocessing for each selected fire and return a status report."""
    if manifest.empty:
        raise ValueError("No EFFIS events met the selection criteria.")
    report = manifest[["id", "fire_id"]].copy()
    report["status"] = "pending"
    report["stage"] = ""
    report["error"] = ""
    path = MANIFEST.with_name("batch_status.csv")

    def save():
        # Write to a temporary file first so readers never see a partially written CSV.
        temp = path.with_suffix(".tmp")
        report.to_csv(temp, index=False)
        temp.replace(path)

    save()
    stages = [
        ("collection", ROOT / "data_collection/02_data_collection_complete.ipynb"),
        ("preprocessing", ROOT / "data_preprocessing/03_data_preprocessing_complete.ipynb"),
    ]
    for index, row in manifest.iterrows():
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
            report.loc[index, "status"] = "complete"
        save()
    return report
