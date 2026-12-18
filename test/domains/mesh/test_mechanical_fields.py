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

"""Tests for common mechanical fields and FE surface export."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from physicsnemo_curator.domains.mesh.filters.cell_data_to_point import CellDataToPointDataFilter
from physicsnemo_curator.domains.mesh.sinks.mesh_vtk import MeshVTKSink


@pytest.mark.requires("mesh")
def test_element_mapping_and_vtp_roundtrip(tmp_path):
    """Count each adjacent element once and preserve mixed shell topology."""
    import pyvista as pv
    from physicsnemo.mesh import Mesh

    points = torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [2., 0., 0.]])
    cells = torch.tensor([[0, 1, 2, 3], [1, 4, 2, 2]])
    mesh = Mesh(
        points=points, cells=cells,
        point_data={"displacement_t000": torch.zeros_like(points), "position_t000": points},
        cell_data={"vtk_cell_type": torch.tensor([9, 5]), "element_id": torch.tensor([10, 11]),
                   "stress_vm_t000": torch.tensor([10., 30.]), "thickness": torch.tensor([2., 4.])},
    )
    mapped = next(CellDataToPointDataFilter()(iter([mesh])))
    torch.testing.assert_close(mapped.point_data["stress_vm_t000"], torch.tensor([10., 20., 20., 10., 30.]))
    torch.testing.assert_close(mapped.point_data["thickness"], torch.tensor([2., 3., 3., 2., 4.]))
    assert "element_id" not in mapped.point_data
    assert "stress_vm_t000" in mapped.cell_data
    sink = MeshVTKSink(str(tmp_path), file_format="vtp")
    [path] = sink(iter([mapped]), 0)
    restored = pv.read(path)
    assert restored.n_points == 5
    assert restored.n_cells == 2
    assert sorted(restored.cell_data["vtk_cell_type"]) == [5, 9]
    np.testing.assert_allclose(restored.point_data["stress_vm_t000"], [10, 20, 20, 10, 30])
    np.testing.assert_allclose(restored.cell_data["stress_vm_t000"], [10, 30])


@pytest.mark.requires("mesh")
def test_mapping_preserves_native_and_missing():
    """Native nodal arrays win; unavailable contributions remain NaN."""
    from physicsnemo.mesh import Mesh

    mesh = Mesh(
        points=torch.zeros((4, 3)), cells=torch.tensor([[0, 1, 2]]),
        point_data={"stress_vm_t000": torch.arange(4, dtype=torch.float32)},
        cell_data={"stress_vm_t000": torch.tensor([100.]), "thickness": torch.tensor([2.])},
    )
    mapped = next(CellDataToPointDataFilter()(iter([mesh])))
    torch.testing.assert_close(mapped.point_data["stress_vm_t000"], mesh.point_data["stress_vm_t000"])
    assert torch.isnan(mapped.point_data["thickness"][3])
    torch.testing.assert_close(mapped.point_data["thickness"][:3], torch.full((3,), 2.))


@pytest.mark.requires("mesh")
def test_optistruct_hdf5_shell_source(tmp_path):
    """Read shell results by node/element IDs, not compound-table order."""
    h5py = pytest.importorskip("h5py")
    from physicsnemo_curator.domains.mesh.sources.optistruct import OptiStructSource

    run = tmp_path / "Run001"
    run.mkdir()
    with h5py.File(run / "model.h5", "w") as f:
        inp = f.create_group("OPTISTRUCT/INPUT")
        res = f.create_group("OPTISTRUCT/RESULT")
        grid = np.array(
            [(30, 0, [1., 1., 0.], 0), (10, 0, [0., 0., 0.], 0),
             (40, 0, [0., 1., 0.], 0), (20, 0, [1., 0., 0.], 0)],
            dtype=[("ID", "i8"), ("CP", "i8"), ("X", "f8", (3,)), ("CD", "i8")],
        )
        inp.create_dataset("NODE/GRID", data=grid)
        inp.create_dataset("PROPERTY/PSHELL", data=np.array([(1, 2.)], dtype=[("PID", "i8"), ("T", "f8")]))
        inp.create_dataset("ELEMENT/CQUAD4", data=np.array(
            [(100, 1, [10, 20, 30, 40], 0, [-1., -1., -1., -1.])],
            dtype=[("EID", "i8"), ("PID", "i8"), ("G", "i8", (4,)), ("TFLAG", "i8"), ("T", "f8", (4,))],
        ))
        res.create_dataset("DOMAINS", data=np.array(
            [(1, 1, 0.), (2, 1, 1.)], dtype=[("ID", "i8"), ("SUBCASE", "i8"), ("TIME_FREQ_EIGR", "f8")]
        ))
        res.create_dataset("NODAL/DISPLACEMENT", data=np.array(
            [(nid, float(d-1), 0., 0., d) for d in (1, 2) for nid in (10, 20, 30, 40)],
            dtype=[("ID", "i8"), ("X", "f8"), ("Y", "f8"), ("Z", "f8"), ("DOMAIN_ID", "i8")],
        ))
        res.create_dataset("ELEMENTAL/STRESS/QUAD4", data=np.array(
            [(100, 10., 0., 0., 30., 0., 0., d) for d in (1, 2)],
            dtype=[("EID", "i8"), ("X1", "f8"), ("Y1", "f8"), ("XY1", "f8"),
                   ("X2", "f8"), ("Y2", "f8"), ("XY2", "f8"), ("DOMAIN_ID", "i8")],
        ))
    source = OptiStructSource(str(tmp_path))
    mesh = next(source[0])
    assert source.run_id(0) == "Run001"
    assert mesh.cells.tolist() == [[1, 3, 0, 2]]
    torch.testing.assert_close(mesh.point_data["position_t001"], mesh.points + mesh.point_data["displacement_t001"])
    torch.testing.assert_close(mesh.cell_data["stress_vm_t001"], torch.tensor([20.], dtype=torch.float64))
    torch.testing.assert_close(mesh.cell_data["thickness"], torch.tensor([2.], dtype=torch.float64))


@pytest.mark.requires("mesh")
def test_radioss_direct_displacement_generated_ids(tmp_path):
    """Accept generated zero node IDs and read nonzero initial displacement."""
    import pyvista as pv
    from physicsnemo_curator.domains.mesh.sources.openradioss import OpenRadiossSource

    run = tmp_path / "Run001"
    run.mkdir()
    ref = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    for t in range(2):
        u = np.full_like(ref, float(t + 1))
        grid = pv.UnstructuredGrid(np.array([4, 0, 1, 2, 3]), np.array([9], dtype=np.uint8), ref + u)
        grid.point_data["NODE_ID"] = np.array([1, 2, 0, 0])
        grid.point_data["Displacement"] = u
        grid.cell_data["ELEMENT_ID"] = np.array([10])
        grid.cell_data["PART_ID"] = np.array([1])
        grid.cell_data["2DELEM_Stress_(layer__1)_"] = np.array([[10., 0., 0., 0., 0., 0., 0., 0., 0.]])
        grid.cell_data["2DELEM_Stress_(layer__2)_"] = np.array([[30., 0., 0., 0., 0., 0., 0., 0., 0.]])
        grid.save(run / f"modelA{t+1:03d}.vtk")
    source = OpenRadiossSource(str(tmp_path), cell_type="mixed", mechanical_fields=True)
    mesh = next(source[0])
    np.testing.assert_allclose(mesh.points.numpy(), ref)
    np.testing.assert_allclose(mesh.point_data["displacement_t001"].numpy(), 2.)
    np.testing.assert_allclose(mesh.cell_data["stress_vm_t001"].numpy(), 20.)
    assert "thickness" not in mesh.cell_data
