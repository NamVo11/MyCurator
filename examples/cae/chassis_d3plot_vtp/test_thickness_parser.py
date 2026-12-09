"""Regression check for HyperMesh multi-part blocks and 0-based d3plot part indexes."""

import tempfile
from pathlib import Path

import numpy as np

from physicsnemo_curator.domains.mesh.sources.d3plot import (
    _compute_node_thickness,
    _parse_k_file,
)

KEYWORD = """*KEYWORD
*PART
$NAME
PSHELL_2_t4.0
         2         2         1         0
$NAME
PSHELL_3_t4.0
         3         3         1         0
$NAME
PSHELL_4_t4.0
         4         4         1         0
$NAME
PSHELL_5_t5.0
         5         5         1         0
*SECTION_SHELL
         2        16  0.833333         5
       4.0       4.0       4.0       4.0
*SECTION_SHELL
         3        16  0.833333         5
       4.0       4.0       4.0       4.0
*SECTION_SHELL
         4        16  0.833333         5
       4.0       4.0       4.0       4.0
*SECTION_SHELL
         5        16  0.833333         5
       5.0       5.0       5.0       5.0
*END
"""

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "test.k"
    path.write_text(KEYWORD)
    thickness = _parse_k_file(path)

expected = {2: 4.0, 3: 4.0, 4: 4.0, 5: 5.0}
assert thickness == expected, (thickness, expected)

# Four disjoint shell quads, indexed 0..3 by Lasso.
conn = np.arange(16).reshape(4, 4)
part_indexes = np.array([0, 1, 2, 3])
actual_part_ids = np.array([2, 3, 4, 5, 269372])
nodal = _compute_node_thickness(conn, part_indexes, thickness, actual_part_ids)
assert np.array_equal(nodal, np.repeat([4.0, 4.0, 4.0, 5.0], 4)), nodal
print("PASS: HyperMesh part/section parser and d3plot part-index mapping")
