"""Write the original graph-indexed points used in the audit figure."""
import csv
from pathlib import Path

d = Path("out_quantum_reassessment")
with (d/"phase.csv").open(newline="") as src, (d/"points.tex").open("w") as out:
    table = list(csv.DictReader(src))
    assert len(table) == 20
    for row in table:
        short = row["basin"] == "A"
        y = float(row["grid_x"])
        assert (y > 0) == short
        color = "sea" if short else "rust"
        out.write(f"\\fill[{color}] ({int(row['i'])},{y:.6f}) circle (2.6pt);\n")
