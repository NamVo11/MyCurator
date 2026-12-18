# SPDX-FileCopyrightText: Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Mechanical shell/line results from OpenRadioss anim_to_vtk output."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from tensordict import TensorDict

from physicsnemo_curator.domains.mesh.sources.openradioss import _von_mises_from_voigt

if TYPE_CHECKING:
    from physicsnemo.mesh import Mesh


def _read_starter(path: Path) -> tuple[dict, dict, dict]:
    """Parse reference nodes, shell-to-part IDs, and TYPE1 shell thickness.

    Supports the fixed-width Starter layout, /PART and /PROP/SHELL (TYPE1).
    Unsupported properties are not guessed.
    """
    nodes, shell_parts, part_props, prop_thick, element_thick = {}, {}, {}, {}, {}
    keyword, data = "", []

    def consume(key, rows):
        if not rows:
            return
        parts = key.upper().split("/")
        try:
            if key.upper() == "/NODE":
                for line in rows:
                    nodes[int(line[:10])] = [float(line[i:i+20]) for i in (10, 30, 50)]
            elif len(parts) >= 3 and parts[1] in {"SHELL", "SH3N"}:
                for line in rows:
                    eid = int(line[:10])
                    shell_parts[eid] = int(parts[2])
                    thick = line[80:100].strip()
                    if thick and float(thick) > 0:
                        element_thick[eid] = float(thick)
            elif len(parts) >= 3 and parts[1] == "PART" and len(rows) >= 2:
                card = rows[1]
                part_props[int(parts[2])] = (int(card[:10]), card[30:50].strip())
            elif len(parts) >= 4 and parts[1] == "PROP" and parts[2] in {"SHELL", "TYPE1"} and len(rows) >= 4:
                value = rows[3][20:40].strip()
                if value:
                    prop_thick[int(parts[3])] = float(value)
        except (ValueError, IndexError) as exc:
            raise ValueError(f"Unsupported or malformed Starter card {key} in {path}") from exc

    for raw in path.read_text(errors="replace").splitlines():
        line = raw.rstrip("\r\n")
        if line.lstrip().startswith("#"):
            continue
        if line.startswith("/"):
            consume(keyword, data)
            keyword, data = line.strip(), []
        else:
            # Blank fixed-width card rows are significant.
            data.append(line)
    consume(keyword, data)
    thickness = {}
    for eid, pid in shell_parts.items():
        if eid in element_thick:
            thickness[eid] = element_thick[eid]
        elif pid in part_props:
            prop, override = part_props[pid]
            if override and float(override) > 0:
                thickness[eid] = float(override)
            elif prop in prop_thick and prop_thick[prop] > 0:
                thickness[eid] = prop_thick[prop]
    return nodes, shell_parts, thickness


def _voigt(array: np.ndarray) -> np.ndarray:
    """Convert a symmetric three-by-three VTK tensor to tensorial Voigt."""
    m = np.asarray(array, dtype=np.float64).reshape(-1, 3, 3)
    m = (m + m.transpose(0, 2, 1)) / 2
    return m[:, [0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]]


def _strain_vm(eps: np.ndarray) -> np.ndarray:
    """Compute equivalent deviatoric strain using tensorial shear."""
    dev = eps[:, :3] - eps[:, :3].mean(axis=1, keepdims=True)
    return np.sqrt((2 / 3) * ((dev ** 2).sum(axis=1) + 2 * (eps[:, 3:] ** 2).sum(axis=1)))


def _layer_names(data, family: str, components: int) -> list[str]:
    """Prefer numbered integration layers; otherwise use upper/lower."""
    names = [
        k for k in data.keys()
        if re.match(family, k, re.IGNORECASE)
        and np.asarray(data[k]).reshape(len(data[k]), -1).shape[1] == components
    ]
    layers = [k for k in names if "layer" in k.lower()]
    return sorted(layers or [k for k in names if "upper" in k.lower() or "lower" in k.lower()] or names)


def read_mechanical_run(run_dir: Path, vtk_glob: str, log) -> Mesh:
    """Read all supported VTK animation states using common physical names.

    Preserve original point/cell IDs and raw exported arrays. Q4, TRIA3,
    lines, vertices, and tetrahedra are retained with explicit VTK types;
    repeated vertices pad shorter rows for the existing Mesh interface.
    Topology/ID changes across frames are rejected.
    """
    import pyvista as pv
    from physicsnemo.mesh import Mesh

    files = sorted(run_dir.glob(vtk_glob))
    if not files:
        raise FileNotFoundError(f"No animation VTK files in {run_dir}")
    first = pv.read(files[0])
    node_ids = np.asarray(first.point_data["NODE_ID"], dtype=np.int64).reshape(-1)
    elem_ids = np.asarray(first.cell_data["ELEMENT_ID"], dtype=np.int64).reshape(-1)
    n, e = first.n_points, first.n_cells
    # anim_to_vtk uses ID 0 for generated nodes (e.g. rigid wall points).
    # Keep their positional indices; only real solver IDs must be unique.
    real_ids = node_ids[node_ids > 0]
    if len(node_ids) != n or len(np.unique(real_ids)) != len(real_ids):
        raise ValueError("Duplicate positive or missing NODE_ID values")
    types = np.asarray(first.celltypes, dtype=np.int64)
    if not np.isin(types, (1, 3, 5, 9, 10)).all():
        raise ValueError("Mechanical source currently supports vertex/line/TRIA3/Q4/tetra cells")
    flat = np.asarray(first.cells, dtype=np.int64)
    conn = np.empty((e, 4), dtype=np.int64)
    offset = 0
    for i in range(e):
        size = int(flat[offset])
        ids = flat[offset + 1:offset + 1 + size]
        if not 1 <= size <= 4:
            raise ValueError("Unsupported animation cell width")
        conn[i, :size] = ids
        conn[i, size:] = ids[-1]
        offset += size + 1
    is_shell = np.isin(types, (5, 9))
    starters = sorted(run_dir.glob("*_0000.rad"))
    if len(starters) > 1:
        raise ValueError(f"Ambiguous Starter deck in {run_dir}")
    nodes, _, thickness = _read_starter(starters[0]) if starters else ({}, {}, {})
    x0 = np.asarray(first.points, dtype=np.float64)
    if "Displacement" in first.point_data:
        u0 = np.asarray(first.point_data["Displacement"], dtype=np.float64)
        reference = x0 - u0
    elif nodes and all(int(i) in nodes for i in node_ids):
        reference = np.array([nodes[int(i)] for i in node_ids], dtype=np.float64)
    else:
        time0 = np.asarray(first.field_data.get("TIME", [np.nan])).reshape(-1)[0]
        if not np.isclose(time0, 0):
            raise ValueError("Cannot determine reference geometry without displacement, Starter nodes or t=0")
        reference = x0
    pd = {"node_id": torch.from_numpy(node_ids)}
    cd = {"element_id": torch.from_numpy(elem_ids), "vtk_cell_type": torch.from_numpy(types)}
    if "PART_ID" in first.cell_data:
        cd["part_id"] = torch.from_numpy(np.asarray(first.cell_data["PART_ID"], dtype=np.int64).reshape(-1))
    th = np.array([thickness.get(int(i), np.nan) if is_shell[j] else np.nan for j, i in enumerate(elem_ids)])
    if np.isfinite(th).any():
        cd["thickness"] = torch.from_numpy(th)
    if is_shell.any() and not np.isfinite(th[is_shell]).all():
        log.warning("Incomplete shell thickness in %s", run_dir)
    times = []
    for t, path in enumerate(files):
        grid = first if t == 0 else pv.read(path)
        if (
            grid.n_points != n or grid.n_cells != e
            or not np.array_equal(np.asarray(grid.point_data["NODE_ID"]).reshape(-1), node_ids)
            or not np.array_equal(np.asarray(grid.cell_data["ELEMENT_ID"]).reshape(-1), elem_ids)
            or not np.array_equal(grid.celltypes, types)
            or not np.array_equal(grid.cells, flat)
        ):
            raise ValueError(f"Animation mesh IDs or connectivity changed: {path}")
        x = np.asarray(grid.points, dtype=np.float64)
        if "Displacement" in grid.point_data:
            u = np.asarray(grid.point_data["Displacement"], dtype=np.float64)
            # Legacy ASCII VTK commonly rounds absolute coordinates to six
            # significant digits; allow that precision, not arbitrary drift.
            tolerance = 2e-5 * np.maximum.reduce([np.abs(x), np.abs(reference), np.abs(u), np.ones_like(x)])
            if np.any(np.abs(x - (reference + u)) > tolerance):
                raise ValueError(f"Inconsistent displacement/reference geometry: {path}")
        else:
            u = x - reference
        pd[f"position_t{t:03d}"] = torch.from_numpy(x)
        pd[f"displacement_t{t:03d}"] = torch.from_numpy(u)
        for k in grid.point_data.keys():
            if k in {"NODE_ID", "Displacement"}:
                continue
            canonical = {"velocity": "velocity", "acceleration": "acceleration", "temperature": "temperature"}
            name = canonical.get(k.lower(), "radioss_" + re.sub(r"[^\w]+", "_", k).strip("_"))
            array = np.asarray(grid.point_data[k])
            if array.dtype.kind in "fiu":
                pd[f"{name}_t{t:03d}"] = torch.from_numpy(np.array(array, copy=True))
        for k in grid.cell_data.keys():
            if k in {"ELEMENT_ID", "PART_ID"}:
                continue
            array = np.asarray(grid.cell_data[k])
            if array.dtype.kind in "fiu":
                name = "radioss_" + re.sub(r"[^\w]+", "_", k).strip("_")
                cd[f"{name}_t{t:03d}"] = torch.from_numpy(np.array(array, copy=True))
        for family, prefix in (
            (r"^2DELEM_Stress", "stress"),
            (r"^2DELEM_(?:Total_)?Strain", "strain"),
            (r"^2DELEM_(?:Plastic_Strain|Plast_Strn)", "plastic_strain"),
        ):
            names = _layer_names(grid.cell_data, family, 9)
            if not names:
                continue
            values = np.nanmean(np.stack([_voigt(grid.cell_data[k]) for k in names], axis=1), axis=1)
            values[~is_shell] = np.nan
            cd[f"{prefix}_voigt_t{t:03d}"] = torch.from_numpy(values)
            scalar = _von_mises_from_voigt(values) if prefix == "stress" else _strain_vm(values)
            cd[f"{prefix}_vm_t{t:03d}"] = torch.from_numpy(scalar)
        names = _layer_names(grid.cell_data, r"^2DELEM_(?:Plastic_Strain|Plast_Strn)", 1)
        if names:
            values = np.nanmean(np.stack([np.asarray(grid.cell_data[k], dtype=float).reshape(-1) for k in names]), axis=0)
            values[~is_shell] = np.nan
            # EPSP is the solver-provided plastic strain scalar for
            # elastoplastic shell laws (not derived from the tensor).
            cd[f"effective_plastic_strain_t{t:03d}"] = torch.from_numpy(values)
        if "TIME" in grid.field_data:
            times.append(float(np.asarray(grid.field_data["TIME"]).reshape(-1)[0]))
    gd = {"num_timesteps": torch.tensor([len(files)], dtype=torch.int64)}
    if len(times) == len(files):
        gd["time"] = torch.tensor(times, dtype=torch.float64)
    log.info("Read %s: %d nodes, %d elements, %d states", run_dir, n, e, len(files))
    return Mesh(
        points=torch.from_numpy(reference), cells=torch.from_numpy(conn),
        point_data=TensorDict(pd, batch_size=[n]),
        cell_data=TensorDict(cd, batch_size=[e]),
        global_data=TensorDict(gd, batch_size=[]),
    )
