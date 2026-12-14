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
# CAD: geometría exacta que OpenCASCADE (cascadio) convierte en triángulos.
STEP_EXTENSIONS = {".step", ".stp"}

SUPPORTED_EXTENSIONS = PYVISTA_EXTENSIONS | TRIMESH_EXTENSIONS | STEP_EXTENSIONS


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
    elif ext in STEP_EXTENSIONS:
        mesh = pv.merge([m for _, m in _step_pieces(path)], merge_points=False)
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


def load_pieces(path: str | Path) -> list[tuple[str, pv.PolyData | list]]:
    """Lee un archivo separando sus objetos con nombre (piezas).

    - GLB/GLTF: cada nodo con geometría es una pieza (con su transformación).
    - OBJ: cada objeto ``o`` es una pieza (o cada grupo ``g`` si no hay ``o``).
    - STEP: cada pieza del ensamblaje (con su colocación). Si una pieza tiene
      varios sólidos, en lugar de su malla va la lista ``(nombre, malla)`` de
      sus sólidos, para poder moverlos juntos o por separado.
    - El resto de formatos no tiene objetos con nombre: una sola pieza.
    """
    path = Path(path)
    ext = path.suffix.lower()
    pieces: list[tuple[str, pv.PolyData]] = []
    if ext in (".glb", ".gltf"):
        pieces = _gltf_pieces(path)
    elif ext == ".obj":
        pieces = _obj_pieces(path)
    elif ext in STEP_EXTENSIONS:
        pieces = [(name, _split_solids(mesh)) for name, mesh in _step_pieces(path)]
        pieces = [
            (name, solids[0] if len(solids) == 1 else
             [(f"{name} · sólido {i}", s) for i, s in enumerate(solids, start=1)])
            for name, solids in pieces
        ]
        if len(pieces) == 1 and isinstance(pieces[0][1], list):
            pieces = pieces[0][1]  # sin un grupo intermedio innecesario
        return pieces
    pieces = [(n, m) for n, m in pieces if m.n_points > 0]
    return pieces if pieces else [(path.stem, load_mesh(path))]


def _gltf_pieces(path: Path) -> list[tuple[str, pv.PolyData]]:
    import trimesh

    loaded = trimesh.load(str(path), process=False)
    if not isinstance(loaded, trimesh.Scene):
        return []
    return _scene_pieces(loaded)


def _scene_pieces(loaded) -> list[tuple[str, pv.PolyData]]:
    pieces = []
    for node_name in loaded.graph.nodes_geometry:
        transform, geom_name = loaded.graph[node_name]
        geom = loaded.geometry[geom_name].copy()
        geom.apply_transform(transform)
        pieces.append((str(node_name), _trimesh_to_pv(geom)))
    return pieces


def _step_pieces(path: Path) -> list[tuple[str, pv.PolyData]]:
    """Convierte un STEP a triángulos, en milímetros y con Z hacia arriba."""
    import io

    import cascadio
    import trimesh

    # Se pasan los bytes y no la ruta para no depender de cómo trate la
    # biblioteca las rutas con tildes. La tolerancia es relativa al tamaño de
    # cada arista para que sirva igual en piezas diminutas y enormes.
    glb = cascadio.load(
        path.read_bytes(), file_type="step",
        tol_linear=0.01, tol_relative=True, tol_angular=0.2,
    )
    if not glb:
        raise ValueError(f"El archivo STEP no es válido o está dañado: {path.name}")
    loaded = trimesh.load(io.BytesIO(glb), file_type="glb", process=False)
    pieces = []
    for i, (name, mesh) in enumerate(_scene_pieces(loaded), start=1):
        if mesh.n_points == 0:
            continue
        mesh.points = mesh.points * 1000.0  # GLB va en metros; en CAD se usa mm
        # Sin nombre propio, el conversor pone un número o un texto genérico.
        if name.isdigit() or name.startswith("Open CASCADE"):
            name = f"Pieza {i}"
        pieces.append((name, mesh))
    if not pieces:
        raise ValueError(f"El archivo no contiene geometría: {path.name}")
    return pieces


def _split_solids(mesh: pv.PolyData) -> list[pv.PolyData]:
    """Separa los sólidos de una pieza STEP, aunque estén en contacto.

    El conversor une todos los sólidos de una pieza en una malla, pero escribe
    sus triángulos en orden, un sólido tras otro. Un sólido termina donde la
    superficie recorrida queda cerrada (cada arista usada un número par de
    veces). Las superficies abiertas no se separan: quedan juntas en una pieza.
    """
    if mesh.n_cells == 0 or not mesh.is_all_triangles:
        return [mesh]
    points = np.asarray(mesh.points)
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    # Cada cara CAD trae sus propios vértices: se unen los que coinciden.
    unique, ids = np.unique(points, axis=0, return_inverse=True)
    tris = ids.reshape(-1)[faces]
    n = len(tris)

    cells = np.hstack([np.full((n, 1), 3), tris]).ravel()
    joined = pv.PolyData(unique, cells).connectivity(extraction_mode="all")
    region = np.asarray(joined.cell_data["RegionId"])
    order = np.argsort(region, kind="stable")
    tris, region = tris[order], region[order]

    edges = np.sort(tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    owner = np.repeat(np.arange(n), 3)
    keep = edges[:, 0] != edges[:, 1]  # triángulos degenerados
    edges, owner = edges[keep], owner[keep]
    _, edge_id, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    edge_id = edge_id.reshape(-1)
    is_open = np.zeros(region.max() + 1, dtype=bool)
    is_open[region[owner[counts[edge_id] % 2 == 1]]] = True

    # Usos 1-2, 3-4… de cada arista: entre ambos la superficie sigue abierta y
    # no se puede cortar.
    closed = ~is_open[region[owner]]
    edge_id, owner = edge_id[closed], owner[closed]
    by_edge = np.lexsort((owner, edge_id))
    first, second = owner[by_edge][0::2], owner[by_edge][1::2]
    pending = np.cumsum(np.bincount(first, minlength=n) - np.bincount(second, minlength=n))

    solids: list[np.ndarray] = []
    cavities: list[np.ndarray] = []
    start = 0
    for end in np.flatnonzero((pending == 0) & ~is_open[region]) + 1:
        chunk = np.arange(start, end)
        chunk = chunk[~is_open[region[chunk]]]
        start = end
        a, b, c = (unique[tris[chunk, k]].astype(float) for k in range(3))
        origin = a[0]
        volume = np.einsum("ij,ij->i", a - origin, np.cross(b - origin, c - origin)).sum()
        (cavities if volume < 0 else solids).append(chunk)
    if not solids:
        return [mesh]

    def box(chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = unique[tris[chunk].ravel()]
        return p.min(axis=0), p.max(axis=0)

    # La pared de una cavidad interna (normales hacia adentro) pertenece al
    # sólido más pequeño que la contiene.
    boxes = [box(s) for s in solids]
    groups = [[s] for s in solids]
    for cavity in cavities:
        lo, hi = box(cavity)
        around = [i for i, (a, b) in enumerate(boxes) if (a <= lo).all() and (b >= hi).all()]
        if around:
            groups[min(around, key=lambda i: np.prod(boxes[i][1] - boxes[i][0]))].append(cavity)
        else:
            groups.append([cavity])
    rest = np.flatnonzero(is_open[region])
    if len(rest):
        groups.append([rest])
    if len(groups) == 1:
        return [mesh]
    groups.sort(key=lambda g: order[g[0]].min())  # en el orden del archivo

    result = []
    for group in groups:
        # Se conservan los vértices originales (aristas vivas del CAD).
        part = faces[np.sort(order[np.concatenate(group)])]
        used, local = np.unique(part, return_inverse=True)
        cells = np.hstack([np.full((len(part), 1), 3), local.reshape(-1, 3)]).ravel()
        result.append(pv.PolyData(points[used], cells))
    return result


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
