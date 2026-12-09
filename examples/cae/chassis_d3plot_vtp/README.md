# Chassis: LS-DYNA d3plot to VTP (first smoke test)

Minimal experimental pipeline on the **Mycurator** branch, using NVIDIA's
`D3PlotSource` as-is. It does **not** edit the upstream reader.

## Setup

From the **repository root** on WSL/Linux, install the project's mesh dependencies:

```bash
uv sync --extra mesh
```

Then put all LS-DYNA continuation files and the exact input keyword file
from the same run in one subdirectory:

```text
examples/cae/chassis_d3plot_vtp/
├── main.py
├── input/
│   └── Run001/
│       ├── d3plot
│       ├── d3plot01
│       └── 1111.k
└── output/                  # generated automatically
```

Files `d3plot` and `d3plot01` must stay together with their original names.
The `.k` file enables thickness extraction; without it the current NVIDIA
reader uses zeros for thickness. The files under `input/` and `output/`
are ignored by Git.

## Run

From the repository root:

```bash
uv run --extra mesh python examples/cae/chassis_d3plot_vtp/main.py
```

If using an already-installed Python environment instead:

```bash
python examples/cae/chassis_d3plot_vtp/main.py
```

Optional arguments:

```bash
python examples/cae/chassis_d3plot_vtp/main.py \
  --input /path/to/runs --output /path/to/vtp --backend python
```

The initial test defaults to `read_stress=True` and `read_k_file=True`.
If stress reading fails, use `--no-stress` to test mesh and displacements only.
Do not use `--no-stress` for the intended final ML dataset.

## Outputs and checks

`output/Run001.vtp` is a **surface VTP**, with:

- Reference coordinates and original shell topology (quad/triangle);
- `thickness` as nodal point data (computed by the NVIDIA reader);
- `displacement_t000`, `displacement_t001`, ... as **actual nodal displacements** (the chassis exporter converts LS-DYNA deformed coordinates to `u(t) = x(t) - X` after verifying state 0 matches reference coordinates);
- `stress_vm_t000`, ... and `effective_plastic_strain_t000`, ...
  as **cell arrays**, *if available in d3plot and enabled*;
- `num_timesteps` as field data.

`output/Run001.json` reports the point/cell counts, triangles/quads, field
names and shapes, number of states, distinct nodal thickness values, and maximum displacement magnitude per state.

The script reopens the VTP and checks that counts and field shapes survived
serialization. **Passing this check does not validate physical correctness**.
Next compare the reference mesh, sample displacement, thickness and stress
with LS-DYNA and check how the GeoTransolver dataloader consumes them.

## Why a small local VTP writer?

The current generic `MeshVTKSink` inherits a mapping where an untagged
4-node cell is interpreted as VTK_TETRA (10). In a shell-only d3plot that
4-node cell should be VTK_QUAD (9). This smoke test therefore constructs
`pyvista.PolyData` faces directly from the shell connectivity. Repeated
vertices in a 4-slot triangle are collapsed to three distinct nodes.

This is deliberately minimal: no WallNodeFilter, stress redefinition,
nodal stress interpolation, F1/F2, load-factor extraction or extra IDs yet.

## Inventory every available field in the source d3plot

Before adding any more conversion logic, list the arrays actually present
(not just those theoretically supported by the LASSO API):

```bash
uv run --extra mesh python examples/cae/chassis_d3plot_vtp/inventory_d3plot.py
```

This writes `output/Run001_d3plot_inventory.json` and prints the field names,
shapes, dtypes, and likely association (node/shell/global/part/etc). The report
is the basis for deciding which arrays can be exported to VTP point/cell data
without lossy averaging or incorrect association.

The two existing shell fields are written as
`cell_stress_vm_tNNN` and `cell_effective_plastic_strain_tNNN`, matching
the prefix expected by PhysicsNeMo Crash's VTP reader.

## Optional generic mechanical fields

The `Mycurator` branch extends `D3PlotSource` with two opt-in flags
(`read_strain` and `read_kinematics`). The chassis smoke test enables
them by default, **only writing fields that are present in the d3plot**:

| Association | Field names | Components |
| --- | --- | --- |
| node | `velocity_tNNN` | x, y, z |
| node | `acceleration_tNNN` | x, y, z |
| shell | `strain_vm_tNNN` | 1 scalar: von Mises-type equivalent total strain from the mean shell strain tensor |

For shell strain, use `*DATABASE_EXTENT_BINARY` with `STRFLG=1`
in the LS-DYNA deck before solving. If unavailable in a run, the
reader emits a warning and omits that field. Do not substitute plastic
strain for total strain: they represent different physical quantities.

To isolate missing data, `main.py` accepts `--no-strain` and
`--no-kinematics`. The current PhysicsNeMo Bumper VTP reader only
automatically converts the known `cell_stress_vm_*` and
`cell_effective_plastic_strain_*` fields into nodal dynamic targets;
adding strain to training targets will require explicit reader/config
support later. This update solely preserves additional outputs in VTP.

The output `strain_vm_tNNN` is **equivalent total strain**, not the
`effective_plastic_strain_tNNN` (accumulated plastic strain). It is
computed from the deviator of the layer-averaged 6-component shell
strain tensor, using engineering shear strain convention; it is not a
direct LS-DYNA output channel. Layer-specific tensors are not exported.
