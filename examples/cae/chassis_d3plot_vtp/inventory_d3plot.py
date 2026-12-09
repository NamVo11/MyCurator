#!/usr/bin/env python3
"""Inventory EVERY array that LASSO can read from the LS-DYNA d3plot.

Does not modify existing files or derive additional physics variables.
Run from the repository root:
  uv run --extra mesh python examples/cae/chassis_d3plot_vtp/inventory_d3plot.py
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from lasso.dyna import ArrayType, D3plot


def classify(name: str, shape: tuple, states: int, nodes: int, shells: int) -> str:
    """Classify by explicit physical association, NOT shape alone."""
    if name.startswith("node_"):
        if shape and shape[0] == states and len(shape) >= 2 and shape[1] == nodes:
            return "node/time"
        if shape and shape[0] == nodes:
            return "node/static"
    if name.startswith("element_shell_"):
        if len(shape) >= 2 and shape[0] == states:
            return "shell/time" if shape[1] == shells else "shell/time (partial count)"
        if shape and shape[0] == shells:
            return "shell/static"
    if name.startswith("global_"):
        return "global"
    if name.startswith("part_"):
        return "part"
    if name.startswith("rigid_"):
        return "rigid"
    if name.startswith("element_"):
        return "other elements"
    return "other"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).parent / "input/Run001/d3plot")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output/Run001_d3plot_inventory.json")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Missing d3plot: {args.input}")

    dp = D3plot(str(args.input))
    arrays = dp.arrays
    coords = arrays.get(ArrayType.node_coordinates)
    shells_arr = arrays.get(ArrayType.element_shell_node_indexes)
    node_state = arrays.get(ArrayType.node_displacement)
    times = arrays.get(ArrayType.global_timesteps)
    if coords is None or shells_arr is None:
        raise RuntimeError("Missing expected node coordinates / shell connectivity")
    n_nodes = len(coords)
    n_shells = len(shells_arr)
    n_states = len(times) if times is not None else (len(node_state) if node_state is not None else 0)

    entries = []
    for key, value in sorted(arrays.items(), key=lambda x: str(x[0])):
        name = str(key)
        try:
            a = np.asarray(value)
            shape = tuple(int(x) for x in a.shape)
            dtype = str(a.dtype)
            count = int(a.size)
            status = "present"
        except (TypeError, ValueError):
            shape, dtype, count, status = (), type(value).__name__, None, "non-rectangular"
        entries.append({
            "name": name, "shape": list(shape), "dtype": dtype, "elements": count,
            "association": classify(name, shape, n_states, n_nodes, n_shells),
            "status": status,
        })

    by_association = dict(Counter(e["association"] for e in entries))
    report = {
        "source": str(args.input),
        "num_nodes": n_nodes,
        "num_shells": n_shells,
        "num_states": n_states,
        "num_available_arrays": len(entries),
        "counts_by_association": by_association,
        "arrays": entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Source: {args.input}")
    print(f"Nodes={n_nodes}, shells={n_shells}, states={n_states}")
    print(f"Available arrays: {len(entries)}")
    for association, count in sorted(by_association.items()):
        print(f"  {association}: {count}")
    print("\nName | Shape | dtype | Association")
    print("-" * 100)
    for row in entries:
        print(f"{row['name']} | {row['shape']} | {row['dtype']} | {row['association']}")
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
