#!/usr/bin/env python3
"""One-run LS-DYNA d3plot -> shell VTP smoke test using NVIDIA's D3PlotSource.

This intentionally bypasses the generic MeshVTKSink's 4-node tetrahedral
inference: LS-DYNA shell cells with 4 distinct vertices are VTK quads.
No modifications are made to NVIDIA's Curator source code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyvista as pv

from physicsnemo_curator.domains.mesh.sources.d3plot import D3PlotSource


def as_numpy(value):
    return value.detach().cpu().numpy()


def shell_faces(connectivity: np.ndarray, n_points: int):
    """Build VTK PolyData faces, handling 3-node shells padded to four slots."""
    if connectivity.ndim != 2 or connectivity.shape[1] not in (3, 4):
        raise ValueError(f"Expected E x 3/4 shell connectivity; got {connectivity.shape}")
    face_chunks = []
    triangles = quads = 0
    for ei, row in enumerate(connectivity):
        # Lasso's shell connectivity may repeat one vertex for triangular shells.
        vertices = list(dict.fromkeys(int(v) for v in row))
        if len(vertices) not in (3, 4):
            raise ValueError(f"Element index {ei}: invalid shell vertices {row.tolist()}")
        if min(vertices) < 0 or max(vertices) >= n_points:
            raise ValueError(f"Element index {ei}: connectivity outside 0..{n_points - 1}")
        face_chunks.extend((len(vertices), *vertices))
        if len(vertices) == 3:
            triangles += 1
        else:
            quads += 1
    return np.asarray(face_chunks, dtype=np.int64), triangles, quads


def write_vtp(mesh, destination: Path) -> dict:
    points = np.asarray(as_numpy(mesh.points), dtype=np.float64)
    cells = np.asarray(as_numpy(mesh.cells), dtype=np.int64)
    faces, triangles, quads = shell_faces(cells, len(points))
    surface = pv.PolyData(points, faces=faces)

    # In the user's LS-DYNA d3plot, the array returned by Lasso as
    # node_displacement holds deformed *absolute coordinates* x(t), even
    # though the D3PlotSource names the fields displacement_tNNN.
    # Require state 0 to be the reference geometry before subtracting
    # X to avoid silently corrupting data from a different encoding.
    raw_t0 = mesh.point_data.get("displacement_t000")
    if raw_t0 is None:
        raise ValueError("Missing displacement_t000: cannot validate coordinate convention")
    if not np.allclose(as_numpy(raw_t0), points, rtol=0.0, atol=1e-8):
        raise ValueError(
            "displacement_t000 is not the reference coordinates; "
            "check whether d3plot already stores actual displacements "
            "before applying x(t) - X."
        )

    for name, tensor in mesh.point_data.items():
        data = as_numpy(tensor)
        if str(name).startswith("displacement_t"):
            # x(t) - X = u(t), in the same order as the original nodes.
            data = np.asarray(data, dtype=np.float64) - points
        surface.point_data[str(name)] = data
    if mesh.cell_data is not None:
        for name, tensor in mesh.cell_data.items():
            field_name = str(name)
            # PhysicsNeMo Crash VTP reader looks for this 'cell_' prefix
            # before projecting element stress/strain to nodal point data.
            if field_name.startswith(("stress_vm_t", "effective_plastic_strain_t")):
                field_name = "cell_" + field_name
            surface.cell_data[field_name] = as_numpy(tensor)
    if mesh.global_data is not None and "num_timesteps" in mesh.global_data:
        surface.field_data["num_timesteps"] = np.asarray(
            as_numpy(mesh.global_data["num_timesteps"])
        ).reshape(-1)

    destination.parent.mkdir(parents=True, exist_ok=True)
    surface.save(destination, binary=True)

    # Roundtrip verification: check geometry, field names and array shapes.
    restored = pv.read(destination)
    if not isinstance(restored, pv.PolyData):
        raise RuntimeError(f"Output is not PolyData: {type(restored).__name__}")
    if restored.n_points != len(points) or restored.n_cells != len(cells):
        raise RuntimeError(
            f"Topology mismatch: source=({len(points)}, {len(cells)}), "
            f"VTP=({restored.n_points}, {restored.n_cells})"
        )
    for association, original, saved in (
        ("point", surface.point_data, restored.point_data),
        ("cell", surface.cell_data, restored.cell_data),
    ):
        for name, value in original.items():
            if name not in saved or saved[name].shape != value.shape:
                raise RuntimeError(f"{association} field lost/changed: {name}")

    thickness = restored.point_data.get("thickness")
    displacement_names = sorted(
        k for k in restored.point_data.keys() if k.startswith("displacement_t")
    )
    displacement_max_norms = {
        name: float(np.linalg.norm(restored.point_data[name], axis=1).max())
        for name in displacement_names
    }
    summary = {
        "file": str(destination),
        "nodes": int(restored.n_points),
        "shell_elements": int(restored.n_cells),
        "triangles": triangles,
        "quads": quads,
        "point_fields": {k: list(np.asarray(v).shape) for k, v in restored.point_data.items()},
        "cell_fields": {k: list(np.asarray(v).shape) for k, v in restored.cell_data.items()},
        "num_timesteps": int(restored.field_data["num_timesteps"][0])
        if "num_timesteps" in restored.field_data else None,
        "thickness_unique": np.unique(thickness).tolist()[:30] if thickness is not None else [],
        "displacement_max_norm_per_state": displacement_max_norms,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).parent / "input")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output")
    parser.add_argument("--backend", choices=("python", "rust"), default="python")
    parser.add_argument(
        "--expected-timesteps", type=int, default=None,
        help="Fail if a run contains fewer or more output states than expected",
    )
    parser.add_argument("--no-stress", action="store_true",
                        help="Only for debugging if stress/epsp loading fails")
    parser.add_argument("--no-strain", action="store_true",
                        help="Skip total shell strain (if not available in d3plot)")
    parser.add_argument("--no-kinematics", action="store_true",
                        help="Skip nodal velocity and acceleration")
    args = parser.parse_args()
    source = D3PlotSource(
        input_dir=str(args.input),
        read_stress=not args.no_stress,
        read_strain=not args.no_strain,
        read_kinematics=not args.no_kinematics,
        read_k_file=True,
        backend=args.backend,
    )
    if not len(source):
        raise SystemExit(
            f"No runs found under {args.input}. Put d3plot, d3plot01 and .k "
            "in input/Run001/."
        )
    runs = sorted(d.parent for d in args.input.rglob("d3plot") if d.is_file())
    for i, run_dir in enumerate(runs):
        print(f"\nReading run {i}: {run_dir}")
        mesh = next(source[i])
        reported = int(as_numpy(mesh.global_data["num_timesteps"]).reshape(-1)[0])
        disp_fields = sorted(
            k for k in mesh.point_data.keys() if str(k).startswith("displacement_t")
        )
        if len(disp_fields) != reported:
            raise RuntimeError(
                f"{run_dir}: {reported} reported states but {len(disp_fields)} displacement arrays"
            )
        print(f"Detected {reported} output states ({disp_fields[0]}..{disp_fields[-1]})")
        if args.expected_timesteps is not None and reported != args.expected_timesteps:
            raise RuntimeError(
                f"{run_dir}: expected {args.expected_timesteps} output states, "
                f"but LS-DYNA/LASSO supplied {reported}; check d3plot and continuation files"
            )
        destination = args.output / f"{run_dir.name}.vtp"
        summary = write_vtp(mesh, destination)
        report = destination.with_suffix(".json")
        report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print(f"OK: {destination} (validation: {report})")


if __name__ == "__main__":
    main()
