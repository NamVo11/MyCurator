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

"""Read OptiStruct HDF5 shell results into the common mechanical Mesh schema.

Supports the OPTISTRUCT/INPUT and RESULT compound-table layout (CQUAD4,
CTRIA3, PSHELL, GRID, real centroid shell results). Requires h5py.
Unknown coordinate systems, multiple subcases and unsupported element
families are rejected rather than silently interpreted.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch
from tensordict import TensorDict

from physicsnemo_curator.core.base import Param, Source
from physicsnemo_curator.core.logging import get_logger
from physicsnemo_curator.domains.mesh.sources.d3plot import _von_mises_from_voigt

if TYPE_CHECKING:
    from collections.abc import Generator

    from physicsnemo.mesh import Mesh


def _indices(ids: np.ndarray, requested: np.ndarray) -> np.ndarray:
    """Resolve IDs into row indices, rejecting missing or duplicate IDs."""
    order = np.argsort(ids)
    sorted_ids = ids[order]
    if len(np.unique(sorted_ids)) != len(ids):
        raise ValueError("Duplicate IDs in HDF5 table")
    index = np.searchsorted(sorted_ids, requested)
    if np.any(index >= len(ids)) or not np.array_equal(sorted_ids[index], requested):
        raise ValueError("HDF5 table is missing required IDs")
    return order[index]


def _state(table, domain: int, ids: np.ndarray, id_key: str) -> np.ndarray:
    """Return a result state aligned with geometry IDs."""
    rows = table[table["DOMAIN_ID"] == domain]
    return rows[_indices(rows[id_key], ids)]


class OptiStructSource(Source["Mesh"]):
    """Read one HDF5 shell result file per run.

    Stress components are in the solver's elemental coordinate system;
    in-plane strain is retained without inventing missing out-of-plane
    strains. The optional zero-out-of-plane approximation is explicitly
    opt-in and is not the full three-dimensional physical strain.
    """

    name: ClassVar[str] = "OptiStruct HDF5"
    description: ClassVar[str] = "Read OptiStruct shell geometry and HDF5 result states"

    @classmethod
    def params(cls) -> list[Param]:
        """Declare Source configuration."""
        return [
            Param(name="input_dir", description="Directory of HDF5 result runs", type=str),
            Param(name="strain_mode", description="In-plane strain only, or explicit zero-out-of-plane approximation",
                  type=str, default="inplane", choices=["inplane", "zero_out_of_plane"]),
        ]

    def __init__(self, input_dir: str, strain_mode: str = "inplane") -> None:
        """Discover one supported HDF5 file per run."""
        self._root = Path(input_dir)
        self._log = get_logger(self)
        if strain_mode not in {"inplane", "zero_out_of_plane"}:
            raise ValueError("Unsupported strain_mode")
        self._strain_mode = strain_mode
        if not self._root.is_dir():
            raise FileNotFoundError(self._root)
        self._files = sorted(p for p in self._root.rglob("*") if p.is_file() and p.suffix.lower() in {".h5", ".hdf5"})
        if not self._files:
            raise FileNotFoundError(f"No HDF5 files under {self._root}")
        names = [p.parent.name for p in self._files]
        if len(set(names)) != len(names):
            raise ValueError("Expected one HDF5 result file per uniquely named run directory")

    def __len__(self) -> int:
        """Return the number of result files."""
        return len(self._files)

    def run_id(self, index: int) -> str:
        """Return the run directory name."""
        return self._files[index].parent.name

    def relative_path(self, index: int) -> str:
        """Return the path relative to the input directory."""
        return self._files[index].relative_to(self._root).as_posix()

    def __getitem__(self, index: int) -> Generator[Mesh]:
        """Yield one mesh with all result states."""
        yield self._read(self._files[index])

    def _read(self, path: Path) -> Mesh:
        """Read supported shell geometry and results from one HDF5 file."""
        import h5py
        from physicsnemo.mesh import Mesh

        with h5py.File(path, "r") as f:
            root = f["OPTISTRUCT"]
            inp, res = root["INPUT"], root["RESULT"]
            grid = inp["NODE/GRID"][:]
            if np.any(grid["CP"] != 0) or np.any(grid["CD"] != 0):
                raise ValueError("Non-global GRID coordinate systems require explicit transformation")
            xyz = grid["X"].astype(np.float64)
            node_ids = grid["ID"]
            props = inp["PROPERTY/PSHELL"][:]
            prop_map = {int(row["PID"]): float(row["T"]) for row in props}
            blocks = []
            cells, types, eids, pids, thickness = [], [], [], [], []
            supported = {"CQUAD4", "CTRIA3", "RBE2", "RBE3", "RBAR", "RROD"}
            unknown = set(inp["ELEMENT"].keys()) - supported
            if unknown:
                raise ValueError(f"Unsupported OptiStruct element families: {sorted(unknown)}")
            for name, vtk_type, result_name in (("CQUAD4", 9, "QUAD4"), ("CTRIA3", 5, "TRIA3")):
                if name not in inp["ELEMENT"]:
                    continue
                rows = inp[f"ELEMENT/{name}"][:]
                conn = _indices(node_ids, rows["G"])
                if conn.shape[1] == 3:
                    conn = np.column_stack((conn, conn[:, -1]))
                cells.append(conn)
                types.extend([vtk_type] * len(rows))
                eids.extend(rows["EID"])
                pids.extend(rows["PID"])
                for row in rows:
                    base = prop_map.get(int(row["PID"]), np.nan)
                    corner = np.asarray(row["T"], dtype=float)
                    # -1 is the unset thickness sentinel in this HDF5 layout.
                    valid = corner >= 0
                    effective = np.full(corner.shape, base)
                    effective[valid] = corner[valid] * base if row["TFLAG"] == 1 else corner[valid]
                    thickness.append(np.mean(effective))
                blocks.append((result_name, rows["EID"]))
            if not blocks:
                raise ValueError("No supported shell elements found")
            conn = np.concatenate(cells)
            if len(set(eids)) != len(eids):
                raise ValueError("Duplicate element IDs")
            pd = {"node_id": torch.from_numpy(node_ids.astype(np.int64))}
            cd = {
                "vtk_cell_type": torch.tensor(types, dtype=torch.int64),
                "element_id": torch.tensor(eids, dtype=torch.int64),
                "property_id": torch.tensor(pids, dtype=torch.int64),
            }
            if np.isfinite(thickness).any():
                cd["thickness"] = torch.tensor(thickness, dtype=torch.float64)
            domains = res["DOMAINS"][:]
            disp_table = res["NODAL/DISPLACEMENT"][:]
            domains = domains[np.isin(domains["ID"], np.unique(disp_table["DOMAIN_ID"]))]
            if not len(domains) or len(np.unique(domains["SUBCASE"])) != 1:
                raise ValueError("Expected one result subcase with displacement states")
            # Preserve the order of the solver's domain table.
            result_tables = {}
            for field in ("STRESS", "STRAIN"):
                for block, _ in blocks:
                    key = f"ELEMENTAL/{field}/{block}"
                    if key in res:
                        result_tables[(field, block)] = res[key][:]
            optional_nodal = {}
            for name in ("VELOCITY", "ACCELERATION"):
                key = f"NODAL/{name}"
                if key in res:
                    optional_nodal[name] = res[key][:]
            for t, domain in enumerate(domains):
                did = int(domain["ID"])
                rows = _state(disp_table, did, node_ids, "ID")
                u = np.column_stack([rows[k] for k in "XYZ"])
                pd[f"displacement_t{t:03d}"] = torch.from_numpy(u)
                pd[f"position_t{t:03d}"] = torch.from_numpy(xyz + u)
                if all(k in rows.dtype.names for k in ("RX", "RY", "RZ")):
                    pd[f"rotation_t{t:03d}"] = torch.from_numpy(np.column_stack([rows[k] for k in ("RX", "RY", "RZ")]))
                for name, table in optional_nodal.items():
                    nodal = _state(table, did, node_ids, "ID")
                    pd[f"{name.lower()}_t{t:03d}"] = torch.from_numpy(np.column_stack([nodal[k] for k in "XYZ"]))
                for field in ("STRESS", "STRAIN"):
                    parts = []
                    for block, ids in blocks:
                        table = result_tables.get((field, block))
                        if table is None:
                            parts.append(np.full((len(ids), 3), np.nan))
                            continue
                        rows = _state(table, did, ids, "EID")
                        layers = np.stack([np.column_stack([rows[f"{k}{j}"] for k in ("X", "Y", "XY")])
                                           for j in (1, 2)], axis=1)
                        parts.append(np.nanmean(layers, axis=1))
                    values = np.concatenate(parts)
                    if not np.isfinite(values).any():
                        continue
                    # HDF5 shell stress is plane stress; retain elemental basis.
                    if field == "STRESS":
                        sig = np.zeros((len(values), 6))
                        sig[:, [0, 1, 3]] = values
                        cd[f"stress_voigt_local_t{t:03d}"] = torch.from_numpy(sig)
                        cd[f"stress_vm_t{t:03d}"] = torch.from_numpy(_von_mises_from_voigt(sig))
                    else:
                        cd[f"strain_inplane_local_t{t:03d}"] = torch.from_numpy(values)
                        if self._strain_mode == "zero_out_of_plane":
                            # Explicit approximation: engineering XY shear / 2,
                            # all unreported components assumed zero.
                            eps = np.zeros((len(values), 6))
                            eps[:, :2] = values[:, :2]
                            eps[:, 3] = values[:, 2] / 2
                            dev = eps[:, :3] - eps[:, :3].mean(axis=1, keepdims=True)
                            equivalent = np.sqrt((2 / 3) * ((dev ** 2).sum(axis=1) + 2 * (eps[:, 3:] ** 2).sum(axis=1)))
                            cd[f"strain_vm_t{t:03d}"] = torch.from_numpy(equivalent)
            gd = {
                "num_timesteps": torch.tensor([len(domains)], dtype=torch.int64),
                "time": torch.from_numpy(domains["TIME_FREQ_EIGR"].copy()),
                "domain_id": torch.from_numpy(domains["ID"].copy()),
                "strain_zero_out_of_plane_approximation": torch.tensor([self._strain_mode == "zero_out_of_plane"]),
            }
        self._log.info("Read %s: %d nodes, %d shells, %d states", path, len(xyz), len(conn), len(domains))
        return Mesh(
            points=torch.from_numpy(xyz), cells=torch.from_numpy(conn.astype(np.int64)),
            point_data=TensorDict(pd, batch_size=[len(xyz)]),
            cell_data=TensorDict(cd, batch_size=[len(conn)]),
            global_data=TensorDict(gd, batch_size=[]),
        )
