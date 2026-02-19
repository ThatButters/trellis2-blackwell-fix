#!/usr/bin/env python3
"""
Minimal example: Photo to 3D-printable STL using TRELLIS.2 on a Blackwell GPU.

This demonstrates the full pipeline with blackwell_fix applied.
Run from the TRELLIS.2 repository root directory.

Usage:
    python img2stl_example.py photo.jpg
    python img2stl_example.py photo.png -o model.stl --height 150
"""

import sys
import os

# ── Step 0: Apply Blackwell patches BEFORE any TRELLIS imports ──
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import blackwell_fix
blackwell_fix.patch_all()

import torch
import argparse
from pathlib import Path
from PIL import Image

# Now safe to import TRELLIS.2
from trellis2.pipelines import Trellis2ImageTo3DPipeline


def main():
    parser = argparse.ArgumentParser(description="Photo to STL via TRELLIS.2 + Blackwell fix")
    parser.add_argument("image", help="Input image path")
    parser.add_argument("-o", "--output", default=None, help="Output STL path")
    parser.add_argument("--height", type=float, default=100.0, help="Target height in mm")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    image_path = Path(args.image)
    stl_path = args.output or f"{image_path.stem}.stl"

    gpu_info = blackwell_fix.get_gpu_info()
    print(f"GPU: {gpu_info['name']} (CC {gpu_info['compute_capability'][0]}.{gpu_info['compute_capability'][1]})")
    print(f"Blackwell: {gpu_info['is_blackwell']}")

    # ── Load model ──
    print("\nLoading TRELLIS.2-4B...")
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    pipeline.cuda()

    # ── Run inference ──
    print("Generating 3D mesh...")
    image = Image.open(str(image_path))
    torch.manual_seed(args.seed)
    mesh = pipeline.run(image)[0]

    # ── Show why the native mesh is broken on Blackwell ──
    v = mesh.vertices.detach().cpu().numpy()
    f = mesh.faces.detach().cpu().numpy()
    print(f"\nNative mesh: {v.shape[0]:,} vertices, {f.shape[0]:,} faces")

    import trimesh
    tm_native = trimesh.Trimesh(vertices=v, faces=f, process=False)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    import numpy as np
    adj = tm_native.face_adjacency
    if len(adj) > 0:
        nf = len(tm_native.faces)
        row = np.concatenate([adj[:, 0], adj[:, 1]])
        col = np.concatenate([adj[:, 1], adj[:, 0]])
        graph = coo_matrix((np.ones(len(row), dtype=np.int32), (row, col)), shape=(nf, nf))
        nc, _ = connected_components(graph, directed=False)
        print(f"Connected components: {nc:,}  <-- this is the bug, should be ~1")
    print("Native mesh is fragmented — using voxel workaround instead\n")

    # ── Extract mesh using voxel workaround ──
    tm = blackwell_fix.voxel_to_mesh(mesh, target_height_mm=args.height)
    tm.export(stl_path)

    size_mb = os.path.getsize(stl_path) / 1e6
    print(f"\nSaved: {stl_path} ({size_mb:.1f} MB)")
    print(f"Vertices: {len(tm.vertices):,}")
    print(f"Faces: {len(tm.faces):,}")
    print(f"Watertight: {tm.is_watertight}")
    print(f"Extents: {tm.extents[0]:.1f} x {tm.extents[1]:.1f} x {tm.extents[2]:.1f} mm")


if __name__ == "__main__":
    main()
