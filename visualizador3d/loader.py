"""Carga de modelos 3D y de secuencias de fotogramas desde carpetas."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pyvista as pv

# Formatos que lee VTK/PyVista directamente.
PYVISTA_EXTENSIONS = {".stl", ".obj", ".ply", ".vtk", ".vtp"}
# Formatos que se leen con trimesh y se convierten a PyVista.
TRIMESH_EXTENSIONS = {".glb", ".gltf", ".off"}

SUPPORTED_EXTENSIONS = PYVISTA_EXTENSIONS | TRIMESH_EXTENSIONS


def file_dialog_filter() -> str:
    patterns = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_EXTENSIONS))
    return f"Modelos 3D ({patterns});;Todos los archivos (*)"


def load_mesh(path: str | Path) -> pv.PolyData:
    """Lee un archivo de modelo y devuelve una malla de superficie PyVista."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe el archivo: {path}")
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Formato no soportado: '{ext}'. Formatos válidos: "
            + ", ".join(sorted(SUPPORTED_EXTENSIONS))
        )

    if ext in PYVISTA_EXTENSIONS:
        data = pv.read(str(path))
        mesh = data if isinstance(data, pv.PolyData) else data.extract_surface()
    else:
        mesh = _load_with_trimesh(path)

    if mesh.n_points == 0:
        raise ValueError(f"El archivo no contiene geometría: {path.name}")
    return mesh


def _load_with_trimesh(path: Path) -> pv.PolyData:
    import trimesh

    loaded = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(loaded, trimesh.PointCloud):
        return pv.PolyData(np.asarray(loaded.vertices, dtype=float))
    vertices = np.asarray(loaded.vertices, dtype=float)
    faces = np.asarray(loaded.faces, dtype=np.int64)
    if len(faces) == 0:
        return pv.PolyData(vertices)
    cells = np.hstack([np.full((len(faces), 1), 3, dtype=np.int64), faces]).ravel()
    return pv.PolyData(vertices, cells)


def _trimesh_to_pv(loaded) -> pv.PolyData:
    vertices = np.asarray(loaded.vertices, dtype=float)
    faces = np.asarray(getattr(loaded, "faces", []), dtype=np.int64)
    if len(faces) == 0:
        return pv.PolyData(vertices)
    cells = np.hstack([np.full((len(faces), 1), 3, dtype=np.int64), faces]).ravel()
    return pv.PolyData(vertices, cells)


def load_pieces(path: str | Path) -> list[tuple[str, pv.PolyData]]:
    """Lee un archivo separando sus objetos con nombre (piezas).

    - GLB/GLTF: cada nodo con geometría es una pieza (con su transformación).
    - OBJ: cada objeto ``o`` es una pieza (o cada grupo ``g`` si no hay ``o``).
    - El resto de formatos no tiene objetos con nombre: una sola pieza.
    """
    path = Path(path)
    ext = path.suffix.lower()
    pieces: list[tuple[str, pv.PolyData]] = []
    if ext in (".glb", ".gltf"):
        pieces = _gltf_pieces(path)
    elif ext == ".obj":
        pieces = _obj_pieces(path)
    pieces = [(n, m) for n, m in pieces if m.n_points > 0]
    return pieces if pieces else [(path.stem, load_mesh(path))]


def _gltf_pieces(path: Path) -> list[tuple[str, pv.PolyData]]:
    import trimesh

    loaded = trimesh.load(str(path), process=False)
    if not isinstance(loaded, trimesh.Scene):
        return []
    pieces = []
    for node_name in loaded.graph.nodes_geometry:
        transform, geom_name = loaded.graph[node_name]
        geom = loaded.geometry[geom_name].copy()
        geom.apply_transform(transform)
        pieces.append((str(node_name), _trimesh_to_pv(geom)))
    return pieces


def _obj_pieces(path: Path) -> list[tuple[str, pv.PolyData]]:
    """Separa un OBJ por objetos. VTK lee la geometría (una celda por línea
    ``f``, en orden) y aquí solo se asigna cada cara al objeto vigente."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    has_o = any(line.startswith("o ") for line in lines)
    key = "o " if has_o else "g "
    names: list[str] = []
    face_owner: list[int] = []
    current = -1
    for line in lines:
        if line.startswith(key):
            name = line[2:].strip() or f"Pieza {len(names) + 1}"
            names.append(name)
            current = len(names) - 1
        elif line.startswith("f "):
            if current < 0:
                names.append("Sin nombre")
                current = 0
            face_owner.append(current)
    if len(set(face_owner)) < 2:
        return []

    mesh = load_mesh(path)
    if mesh.n_cells != len(face_owner):
        return []  # el archivo tiene otras celdas (líneas, puntos): no se separa
    owner = np.asarray(face_owner)
    pieces = []
    for idx, name in enumerate(names):
        ids = np.flatnonzero(owner == idx)
        if len(ids):
            part = mesh.extract_cells(ids).extract_surface(algorithm="dataset_surface").clean()
            pieces.append((name, part))
    return pieces


def _natural_key(name: str) -> list:
    """Orden "natural": frame_2 antes que frame_10."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def list_sequence(folder: str | Path) -> list[Path]:
    """Archivos de modelo soportados de ``folder``, en orden natural."""
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"No es una carpeta: {folder}")
    files = [
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if not files:
        raise ValueError(f"La carpeta no contiene modelos 3D soportados: {folder}")
    return sorted(files, key=lambda p: _natural_key(p.name))
