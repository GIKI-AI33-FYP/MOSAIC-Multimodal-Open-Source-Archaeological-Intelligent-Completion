"""Mesh / point-cloud IO with lazy optional dependencies.

``trimesh`` and ``open3d`` are both optional. The formats we own end-to-end
(``.npy``, ``.npz``, ``.xyz``, ascii ``.ply``) are handled with numpy so the
data pipeline and its tests never require a heavyweight geometry stack.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

import numpy as np

from mosaic.utils.logging import get_logger

logger = get_logger("utils.io")

__all__ = [
    "MESH_EXTENSIONS",
    "POINTCLOUD_EXTENSIONS",
    "find_geometry_files",
    "load_mesh",
    "sample_mesh_surface",
    "load_point_cloud",
    "save_point_cloud",
    "write_ply",
    "read_ply",
]

MESH_EXTENSIONS = (".obj", ".ply", ".stl", ".off", ".glb", ".gltf", ".dae", ".fbx")
POINTCLOUD_EXTENSIONS = (".npy", ".npz", ".xyz", ".pts", ".pcd", ".ply", ".txt")


def _require(module: str, hint: str):
    """Import an optional dependency with an actionable error message."""
    try:
        return __import__(module)
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            f"'{module}' is required for this operation but is not installed. {hint}"
        ) from exc


def find_geometry_files(
    root: Union[str, Path],
    extensions: Sequence[str] = MESH_EXTENSIONS,
    recursive: bool = True,
    limit: Optional[int] = None,
) -> List[Path]:
    """List geometry files under ``root``, sorted for reproducible splits."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Data root does not exist: {root}")
    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    pattern = "**/*" if recursive else "*"
    files = sorted(
        p for p in root.glob(pattern) if p.is_file() and p.suffix.lower() in exts
    )
    return files[:limit] if limit is not None else files


# ----------------------------------------------------------------------
# meshes
# ----------------------------------------------------------------------
def load_mesh(path: Union[str, Path]):
    """Load a mesh via trimesh, always returning a single concatenated Trimesh.

    Scene files (``.glb``, multi-object ``.obj``) load as a ``Scene``; we merge
    them because artifact scans are a single physical object.
    """
    trimesh = _require("trimesh", "Install with: pip install trimesh")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Mesh not found: {path}")

    mesh = trimesh.load(str(path), force="mesh", process=False)
    if hasattr(mesh, "geometry") and not hasattr(mesh, "faces"):  # Scene
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
    if not hasattr(mesh, "faces") or len(mesh.faces) == 0:
        raise ValueError(f"{path} contains no faces; is it a point cloud?")
    return mesh


def sample_mesh_surface(
    mesh,
    n_points: int,
    seed: Optional[int] = None,
    method: str = "area",
) -> np.ndarray:
    """Sample ``n_points`` uniformly over a mesh surface.

    ``method='area'`` is area-weighted random sampling (fast, the standard for
    ShapeNet-style benchmarks). ``method='poisson'`` oversamples then applies
    farthest point sampling for a more even blue-noise distribution - slower,
    but noticeably better for thin artifact features such as handles and rims.
    """
    trimesh = _require("trimesh", "Install with: pip install trimesh")
    if seed is not None:
        np.random.seed(seed)

    if method == "area":
        points, _ = trimesh.sample.sample_surface(mesh, n_points)
        return np.asarray(points, dtype=np.float32)

    if method == "poisson":
        import torch

        from mosaic.utils.pointcloud import fps_subsample

        oversample = min(n_points * 4, 200_000)
        points, _ = trimesh.sample.sample_surface(mesh, oversample)
        tensor = torch.from_numpy(np.asarray(points, dtype=np.float32))
        return fps_subsample(tensor, n_points, deterministic=True).numpy()

    raise ValueError(f"Unknown surface sampling method '{method}' (area|poisson)")


# ----------------------------------------------------------------------
# point clouds
# ----------------------------------------------------------------------
def load_point_cloud(path: Union[str, Path], key: str = "points") -> np.ndarray:
    """Load a point cloud as an ``(N, 3)`` float32 array."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Point cloud not found: {path}")
    suffix = path.suffix.lower()

    if suffix == ".npy":
        points = np.load(path)
    elif suffix == ".npz":
        with np.load(path) as data:
            if key in data:
                points = data[key]
            else:  # fall back to the first array in the archive
                first = list(data.keys())[0]
                points = data[first]
    elif suffix in (".xyz", ".pts", ".txt"):
        points = np.loadtxt(path)
    elif suffix == ".ply":
        points = read_ply(path)
    elif suffix == ".pcd":
        o3d = _require("open3d", "Install with: pip install open3d")
        points = np.asarray(o3d.io.read_point_cloud(str(path)).points)
    else:
        raise ValueError(f"Unsupported point cloud format: {suffix}")

    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"{path} did not parse to an (N, >=3) array: {points.shape}")
    return np.ascontiguousarray(points[:, :3])


def save_point_cloud(points: np.ndarray, path: Union[str, Path]) -> Path:
    """Save an ``(N, 3)`` cloud, choosing the writer from the file suffix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    suffix = path.suffix.lower()

    if suffix == ".npy":
        np.save(path, points)
    elif suffix == ".npz":
        np.savez_compressed(path, points=points)
    elif suffix in (".xyz", ".pts", ".txt"):
        np.savetxt(path, points, fmt="%.6f")
    elif suffix == ".ply":
        write_ply(points, path)
    else:
        raise ValueError(f"Unsupported point cloud format for writing: {suffix}")
    return path


def write_ply(points: np.ndarray, path: Union[str, Path], binary: bool = True) -> Path:
    """Write a minimal vertex-only PLY (no trimesh/open3d needed).

    PLY is what MeshLab, Blender and the Gradio 3D viewer all read, so it is our
    interchange format for qualitative figures.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)

    fmt = "binary_little_endian 1.0" if binary else "ascii 1.0"
    header = (
        "ply\n"
        f"format {fmt}\n"
        f"element vertex {len(points)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    )
    if binary:
        with open(path, "wb") as fh:
            fh.write(header.encode("ascii"))
            fh.write(points.astype("<f4").tobytes())
    else:
        with open(path, "w", encoding="ascii") as fh:
            fh.write(header)
            for x, y, z in points:
                fh.write(f"{x:.6f} {y:.6f} {z:.6f}\n")
    return path


def read_ply(path: Union[str, Path]) -> np.ndarray:
    """Read vertices from an ascii or binary-little-endian PLY.

    Handles the subset of PLY we write plus the common ShapeNet/Smithsonian
    exports; anything more exotic falls through to trimesh.
    """
    path = Path(path)
    with open(path, "rb") as fh:
        raw_header = b""
        while b"end_header" not in raw_header:
            chunk = fh.readline()
            if not chunk:
                raise ValueError(f"{path}: reached EOF before 'end_header'")
            raw_header += chunk
        header_lines = raw_header.decode("ascii", errors="replace").splitlines()
        data_offset = fh.tell()

    fmt = None
    n_vertices = 0
    properties: List[tuple] = []
    in_vertex_element = False
    for line in header_lines:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            in_vertex_element = parts[1] == "vertex"
            if in_vertex_element:
                n_vertices = int(parts[2])
        elif parts[0] == "property" and in_vertex_element:
            if parts[1] == "list":
                in_vertex_element = False  # unsupported layout -> use trimesh
                properties = []
                break
            properties.append((parts[1], parts[2]))

    if fmt is None or not properties:
        return _read_ply_via_trimesh(path)

    names = [name for _, name in properties]
    if not {"x", "y", "z"}.issubset(names):
        return _read_ply_via_trimesh(path)

    if fmt == "ascii":
        rows = np.loadtxt(path, skiprows=len(header_lines), max_rows=n_vertices)
        rows = np.atleast_2d(rows)
        cols = [names.index(a) for a in ("x", "y", "z")]
        return np.ascontiguousarray(rows[:, cols].astype(np.float32))

    if fmt == "binary_little_endian":
        np_types = {
            "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
            "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
            "ushort": "<u2", "uint16": "<u2", "short": "<i2", "int16": "<i2",
            "uint": "<u4", "uint32": "<u4", "int": "<i4", "int32": "<i4",
        }
        try:
            dtype = np.dtype([(name, np_types[typ]) for typ, name in properties])
        except KeyError:
            return _read_ply_via_trimesh(path)
        data = np.fromfile(path, dtype=dtype, count=n_vertices, offset=data_offset)
        return np.ascontiguousarray(
            np.stack([data["x"], data["y"], data["z"]], axis=-1).astype(np.float32)
        )

    return _read_ply_via_trimesh(path)


def _read_ply_via_trimesh(path: Path) -> np.ndarray:
    trimesh = _require(
        "trimesh",
        f"{path} uses a PLY layout the built-in reader does not handle. "
        "Install with: pip install trimesh",
    )
    loaded = trimesh.load(str(path), process=False)
    return np.asarray(loaded.vertices, dtype=np.float32)
