"""Execute Part A of the demo notebook and save the executed copy.

Requires a registered Jupyter kernel named "arabert-venv":
    .venv\\Scripts\\python.exe -m ipykernel install --user --name arabert-venv
    .venv\\Scripts\\python.exe scripts\\test_demo_notebook.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "demo_arabert_5min.ipynb"
OUTPUT = ROOT / "demo_arabert_5min_executed.ipynb"

nb = nbformat.read(SOURCE, as_version=4)

# Keep only Part A: stop at the Part B markdown cell.
part_a = []
for cell in nb.cells:
    if cell.cell_type == "markdown" and "# Part B" in cell.source:
        break
    part_a.append(cell)
nb.cells = part_a

client = NotebookClient(
    nb,
    timeout=900,
    kernel_name="arabert-venv",
    resources={"metadata": {"path": str(ROOT)}},
)
print(f"Executing {len(nb.cells)} cells from {SOURCE.name} ...")
client.execute()
nbformat.write(nb, OUTPUT)
print("Wrote", OUTPUT)
