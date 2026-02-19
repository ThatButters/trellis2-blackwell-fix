# Contributing

This project exists because TRELLIS.2's mesh extraction is broken on NVIDIA Blackwell GPUs and there's no official fix yet. Contributions that improve the workaround or find a proper fix are very welcome.

## High-Impact Areas

### 1. Fix the Dual Grid Mesh Extraction (Holy Grail)

The real fix is making `flexible_dual_grid_to_mesh` work correctly on Blackwell. TRELLIS.2 internally computes `dual_vertices` — float-precision per-voxel offsets that contain sub-voxel surface detail. The current workaround discards this data and falls back to integer voxel coordinates, which is why the output has visible voxel staircases.

If you can intercept `dual_vertices`, `intersected_flag`, and `split_weight` from the TRELLIS pipeline and build a correct mesh from them, the quality improvement would be dramatic.

**What we know:**
- The CUDA implementation of `flexible_dual_grid_to_mesh` (in `o_voxel`) produces ~13K disconnected fragments on Blackwell
- A pure Python/NumPy CPU reimplementation produces ~14K fragments — same problem
- This suggests the issue may be in the data produced by upstream CUDA operations, not in the mesh extraction logic itself
- The `intersected_flag` and `dual_vertices` tensors may contain incorrect values when computed on sm_120

### 2. Better Surface Quality

The current voxel marching cubes approach is limited to grid resolution (~0.1mm at typical print scales). Ideas:

- **Adaptive smoothing**: Stronger smoothing on flat areas, less on high-curvature features
- **Mesh decimation + subdivision**: Decimate the marching cubes output, then Loop-subdivide for smooth surfaces
- **Dual contouring**: Use the voxel data with estimated normals for sharper features
- **Screened Poisson**: If someone can get consistent normals from the sparse voxel shell

### 3. ComfyUI Integration

A ComfyUI node that wraps `blackwell_fix.patch_all()` + `voxel_to_mesh()` would make this accessible to the large ComfyUI-TRELLIS2 community.

### 4. Testing on Other Blackwell GPUs

This has only been tested on RTX 5070 Ti. Confirmation on RTX 5070, 5080, and 5090 would be valuable. The issue is expected to affect all sm_120 devices.

## Development Setup

```bash
git clone https://github.com/YOUR_USERNAME/trellis2-blackwell-fix
cd trellis2-blackwell-fix

# Requires a working TRELLIS.2 installation
# See: https://github.com/microsoft/TRELLIS.2
pip install numpy scipy scikit-image trimesh
```

## Submitting Changes

1. Fork the repository
2. Create a feature branch
3. Test on an actual Blackwell GPU if possible
4. Submit a pull request with a clear description of what changed and why

## Reporting Issues

If you have a Blackwell GPU and see different behavior than described in the README, please open an issue with:
- GPU model and driver version (`nvidia-smi`)
- PyTorch version (`python -c "import torch; print(torch.__version__)"`)
- TRELLIS.2 version / commit hash
- Full error output or description of the broken mesh
