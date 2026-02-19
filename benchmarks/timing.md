# Benchmarks

Tested on RTX 5070 Ti (16GB VRAM), Ubuntu 22.04 (WSL2), PyTorch 2.7.0+cu128, TRELLIS.2-4B.

## Pipeline Timing

| Stage | Time |
|---|---|
| Background removal (rembg) | ~15s |
| TRELLIS.2 inference (512³) | ~120-180s |
| Voxel mesh reconstruction (ds=1, subprocess) | ~60-90s |
| **Total** | **~200-285s** |

## Mesh Reconstruction Detail

| Step | Time | Notes |
|---|---|---|
| Coarse interior fill (ds=4) | ~2s | 6-9M cells, morphological close + fill_holes |
| Fine grid population (ds=1) | ~3s | 370-400M cells |
| Coarse interior upscale (4x zoom) | ~5s | scipy.ndimage.zoom, order=3 |
| Gaussian smoothing (sigma=1.5) | ~15s | In-place, ~1.5GB float32 |
| Marching cubes | ~20s | scikit-image |
| Connected components + cleanup | ~10s | scipy sparse graph |
| Taubin mesh smoothing (50 iter) | ~5-15s | Depends on face count |

## Output Characteristics

| Metric | ds=2 (previous) | ds=1 (current) |
|---|---|---|
| Grid resolution | ~310x290x510 | ~620x580x1025 |
| Voxel size (at 100mm height) | ~0.2mm | ~0.1mm |
| Vertices | ~990K | ~3-4M |
| Faces | ~2M | ~7-8M |
| STL file size | ~100MB | ~350-400MB |
| Watertight | Yes | Yes |
| Peak RAM (subprocess) | ~3GB | ~4-6GB |

## Comparison with Native CuMesh (on supported GPUs)

The native CuMesh remeshing pipeline produces higher-quality meshes with smooth
surfaces and proper triangle topology. On Blackwell GPUs, it silently produces
garbage (thousands of disconnected fragments). The voxel workaround produces
functional geometry at voxel-grid resolution, suitable for 3D printing at
typical FDM layer heights (0.1-0.3mm).

## Memory Notes

TRELLIS.2 inference retains ~10-15GB of CPU memory even after `del pipeline`
and `gc.collect()`. The mesh reconstruction is run in a subprocess to avoid
OOM when allocating the full-resolution voxel grid. With 32GB+ system RAM,
the subprocess approach is not necessary.
