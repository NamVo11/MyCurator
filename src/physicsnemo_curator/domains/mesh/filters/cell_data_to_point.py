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

"""Map mechanical element fields to nodes while retaining element data."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, ClassVar

import torch

from physicsnemo_curator.core.base import Filter, Param
from physicsnemo_curator.core.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Generator

    from physicsnemo.mesh import Mesh

_PHYSICAL = re.compile(
    r"^(?:thickness|(?:thickness|stress_voigt|stress_vm|strain_voigt|strain_vm|"
    r"plastic_strain_voigt|plastic_strain_vm|effective_plastic_strain)_t\d+)$"
)


class CellDataToPointDataFilter(Filter["Mesh"]):
    """Average physical fields over incident elements (one mesh in, one out).

    Count repeated padding vertices only once. Ignore nonfinite components;
    nodes without valid contributors receive NaN. Preserve native point fields.
    """

    name: ClassVar[str] = "Cell Data to Point Data"
    description: ClassVar[str] = "Average mechanical element fields at nodes"

    @classmethod
    def params(cls) -> list[Param]:
        """Return configurable parameters."""
        return []

    def __init__(self) -> None:
        """Initialize the stateless filter."""
        self._log = get_logger(self)

    def __call__(self, items: Generator[Mesh]) -> Generator[Mesh]:
        """Yield meshes with additional nodal physical fields."""
        for mesh in items:
            keys = [
                k for k in mesh.cell_data.keys()
                if isinstance(k, str) and _PHYSICAL.fullmatch(k) and k not in mesh.point_data
            ]
            if not keys:
                yield mesh
                continue
            cells = mesh.cells.long()
            if not cells.numel():
                raise ValueError("Cannot map element fields without connectivity")
            if torch.any(cells >= mesh.n_points):
                raise ValueError("Cell connectivity references an invalid node")
            eids = torch.arange(cells.shape[0], device=cells.device)[:, None].expand_as(cells)
            valid = cells >= 0
            incidence = torch.unique(eids[valid] * mesh.n_points + cells[valid])
            elem = torch.div(incidence, mesh.n_points, rounding_mode="floor")
            node = incidence % mesh.n_points
            result = mesh.point_data.clone(recurse=False)
            for key in keys:
                field = mesh.cell_data[key]
                if not field.is_floating_point():
                    field = field.to(torch.float64)
                values = field.reshape(field.shape[0], -1)[elem]
                finite = torch.isfinite(values)
                total = values.new_zeros((mesh.n_points, values.shape[1]))
                count = values.new_zeros(total.shape)
                total.index_add_(0, node, torch.where(finite, values, 0.0))
                count.index_add_(0, node, finite.to(values.dtype))
                result[key] = torch.where(count > 0, total / count.clamp_min(1), torch.nan).reshape(
                    mesh.n_points, *field.shape[1:]
                )
            yield mesh.with_data(point_data=result)
