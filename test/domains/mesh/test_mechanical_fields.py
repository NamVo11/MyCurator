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
