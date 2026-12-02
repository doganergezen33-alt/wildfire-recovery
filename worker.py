"""Run one stage in an isolated Python process using its notebook code cells."""
import json
from pathlib import Path
import sys

from IPython.display import display

if __name__ == "__main__":
    notebook = Path(sys.argv[1])
    namespace = {"__name__": "__main__", "display": display}
    for index, cell in enumerate(json.loads(notebook.read_text())["cells"], 1):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            exec(compile(source, f"{notebook.name}, cell {index}", "exec"), namespace)
