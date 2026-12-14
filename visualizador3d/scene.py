"""Escena con varios objetos: árbol archivo → piezas.

Cada nodo tiene una *colocación* (posición, rotación y escala que el usuario
fija, con el mouse o con números) y, opcionalmente, una *animación propia*
inicial → final que se suma a la colocación (desplazamiento relativo, útil para
vistas explosionadas).

- Un archivo con una sola pieza es un nodo hoja (tiene ``frames``).
- Un archivo con varias piezas es un grupo; sus hijos son las piezas.
- Una carpeta de fotogramas es un único nodo hoja con varios ``frames``.
"""

from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass, field, replace

import numpy as np
import pyvista as pv
import vtk

from .animation import (
    CameraPose,
    TransformSettings,
    Vec3,
    bounds_center,
    interpolate_rotation,
    keyframe_segment,
    rotation_matrix_xyz,
    transform_bounds,
    transform_matrix,
    union_bounds,
)

_ids = itertools.count(1)


@dataclass
class Placement:
    translation: Vec3 = (0.0, 0.0, 0.0)
    rotation_deg: Vec3 = (0.0, 0.0, 0.0)
    scale: Vec3 = (1.0, 1.0, 1.0)

    def matrix(self, pivot: np.ndarray) -> np.ndarray:
        """Escala y rota respecto de ``pivot`` y luego traslada."""
        linear = rotation_matrix_xyz(np.asarray(self.rotation_deg, float)) @ np.diag(self.scale)
        m = np.eye(4)
        m[:3, :3] = linear
        m[:3, 3] = pivot + np.asarray(self.translation, float) - linear @ pivot
        return m

    @staticmethod
    def from_matrix(m: np.ndarray, pivot: np.ndarray) -> Placement:
        """Inversa de :meth:`matrix` (para matrices sin cizalla)."""
        linear = m[:3, :3]
        scale = np.linalg.norm(linear, axis=0)
        scale = np.where(scale < 1e-12, 1e-12, scale)
        rot = linear / scale
        rot_deg = euler_xyz_from_matrix(rot)
        translation = m[:3, 3] - pivot + linear @ pivot
        return Placement(
            tuple(float(x) for x in translation),
            tuple(float(x) for x in rot_deg),
            tuple(float(x) for x in scale),
        )


def interpolate_placement(a: Placement, b: Placement, t: float) -> Placement:
    """Colocación intermedia: posición y escala en línea recta, rotación por el
    giro más corto."""
    def lerp(p: Vec3, q: Vec3) -> Vec3:
        return tuple(float(x + t * (y - x)) for x, y in zip(p, q))

    rotation = a.rotation_deg
    if a.rotation_deg != b.rotation_deg:
        r = interpolate_rotation(rotation_matrix_xyz(np.asarray(a.rotation_deg, float)),
                                 rotation_matrix_xyz(np.asarray(b.rotation_deg, float)), t)
        rotation = tuple(float(x) for x in euler_xyz_from_matrix(r))
    return Placement(lerp(a.translation, b.translation), rotation, lerp(a.scale, b.scale))


@dataclass(frozen=True)
class ViewKeyframe:
    """Vista clave: la cámara y dónde está cada objeto y pieza."""

    pose: CameraPose
    placements: dict[int, Placement]


def same_placement(a: Placement, b: Placement) -> bool:
    return all(np.allclose(p, q, atol=1e-6) for p, q in (
        (a.translation, b.translation), (a.rotation_deg, b.rotation_deg), (a.scale, b.scale)))


def placement_tracks(views: list[dict[int, Placement]]) -> dict[int, list[Placement]]:
    """Recorrido {id: colocación en cada vista} de los nodos que cambian de una
    vista a otra. Los que no cambian quedan fuera y usan su colocación actual.

    Si un nodo falta en una vista (se agregó después de capturarla), toma la
    colocación de la vista siguiente que lo tenga o, si no hay, de la anterior.
    """
    tracks = {}
    for node_id in {i for view in views for i in view}:
        captured = [view.get(node_id) for view in views]
        known = [p for p in captured if p is not None]
        if all(same_placement(known[0], p) for p in known[1:]):
            continue
        following = None
        for k in range(len(captured) - 1, -1, -1):
            if captured[k] is None:
                captured[k] = following
            following = captured[k]
        for k in range(1, len(captured)):
            if captured[k] is None:
                captured[k] = captured[k - 1]
        tracks[node_id] = captured
    return tracks


def placements_at(tracks: dict[int, list[Placement]], t: float) -> dict[int, Placement]:
    """Colocación de cada nodo de ``tracks`` en el tiempo ``t``."""
    result = {}
    for node_id, track in tracks.items():
        i, local = keyframe_segment(len(track), t)
        result[node_id] = interpolate_placement(track[i], track[i + 1], local)
    return result


def euler_xyz_from_matrix(r: np.ndarray) -> np.ndarray:
    """Ángulos (grados) tales que ``rotation_matrix_xyz(ángulos) == r``."""
    sy = -r[2, 0]
    sy = max(-1.0, min(1.0, sy))
    ry = math.asin(sy)
    if abs(sy) < 0.999999:
        rx = math.atan2(r[2, 1], r[2, 2])
        rz = math.atan2(r[1, 0], r[0, 0])
    else:  # bloqueo de cardán (ry = ±90°): se fija rz = 0
        rz = 0.0
        rx = math.atan2(r[0, 1], r[1, 1]) if sy > 0 else math.atan2(-r[0, 1], r[1, 1])
    return np.degrees([rx, ry, rz])


@dataclass
class SceneNode:
    name: str
    frames: list[pv.PolyData] = field(default_factory=list)  # vacío en grupos
    children: list[SceneNode] = field(default_factory=list)
    placement: Placement = field(default_factory=Placement)
    animation: TransformSettings = field(default_factory=TransformSettings)
    color: str | None = None  # None = hereda del grupo o del color del modelo
    visible: bool = True
    locked: bool = False  # bloqueado: ni él ni sus piezas se pueden editar
    parent: SceneNode | None = field(default=None, repr=False, compare=False)
    id: int = field(default_factory=lambda: next(_ids))

    # ------------------------------------------------------------------ #
    @property
    def is_group(self) -> bool:
        return not self.frames

    @property
    def is_sequence(self) -> bool:
        return len(self.frames) > 1

    def add_child(self, child: SceneNode) -> None:
        child.parent = self
        self.children.append(child)

    def leaves(self) -> list[SceneNode]:
        if not self.is_group:
            return [self]
        return [leaf for c in self.children for leaf in c.leaves()]

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()

    def effective_visible(self) -> bool:
        node = self
        while node is not None:
            if not node.visible:
                return False
            node = node.parent
        return True

    def effective_locked(self) -> bool:
        node = self
        while node is not None:
            if node.locked:
                return True
            node = node.parent
        return False

    def effective_color(self, default: str) -> str:
        node = self
        while node is not None:
            if node.color:
                return node.color
            node = node.parent
        return default

    # ------------------------------------------------------------------ #
    # Geometría
    # ------------------------------------------------------------------ #
    def raw_bounds(self) -> tuple[float, ...]:
        """Caja de la geometría tal como viene del archivo, sin ninguna
        colocación. No cambia al mover piezas, así el pivote es estable."""
        if not self.is_group:
            return union_bounds([f.bounds for f in self.frames])
        return union_bounds([c.raw_bounds() for c in self.children])

    def pivot(self) -> np.ndarray:
        return bounds_center(self.raw_bounds())

    # ``placements`` reemplaza la colocación de los nodos que contiene: son las
    # posiciones intermedias de la animación por vistas.
    def local_matrix(self, t: float, animated: bool = True,
                     placements: dict[int, Placement] | None = None) -> np.ndarray:
        """Colocación del nodo respecto de su padre, más su animación propia
        (relativa a la colocación) si ``animated``."""
        pivot = self.pivot()
        placed = (placements or {}).get(self.id, self.placement).matrix(pivot)
        if not animated or not self.animation.enabled:
            return placed
        placed_center = (placed @ np.append(pivot, 1.0))[:3]
        return transform_matrix(self.animation, placed_center, t) @ placed

    def world_matrix(self, t: float = 0.0, animated: bool = True,
                     placements: dict[int, Placement] | None = None) -> np.ndarray:
        m = self.local_matrix(t, animated, placements)
        node = self.parent
        while node is not None:
            m = node.local_matrix(t, animated, placements) @ m
            node = node.parent
        return m

    def world_bounds(self, t: float = 0.0, animated: bool = True,
                     placements: dict[int, Placement] | None = None) -> tuple[float, ...]:
        """Caja del nodo en la escena (la de un grupo incluye a sus hijos)."""
        if self.is_group:
            boxes = [c.world_bounds(t, animated, placements) for c in self.children]
            return union_bounds(boxes) if boxes else (0, 0, 0, 0, 0, 0)
        return transform_bounds(
            union_bounds([f.bounds for f in self.frames]),
            self.world_matrix(t, animated, placements),
        )


@dataclass
class Scene:
    roots: list[SceneNode] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    @staticmethod
    def from_meshes(meshes: list[pv.PolyData], name: str = "Modelo") -> Scene:
        """Escena con un único objeto (una malla, o una secuencia de fotogramas)."""
        return Scene([SceneNode(name, frames=list(meshes))])

    @property
    def is_empty(self) -> bool:
        return not self.visible_leaves()

    @property
    def has_sequence(self) -> bool:
        return any(leaf.is_sequence for leaf in self.all_leaves())

    def all_leaves(self) -> list[SceneNode]:
        return [leaf for r in self.roots for leaf in r.leaves()]

    def visible_leaves(self) -> list[SceneNode]:
        return [leaf for leaf in self.all_leaves() if leaf.effective_visible()]

    def walk(self):
        for r in self.roots:
            yield from r.walk()

    def find(self, node_id: int) -> SceneNode | None:
        return next((n for n in self.walk() if n.id == node_id), None)

    def topmost(self, node_ids) -> list[SceneNode]:
        """Nodos con esos ids, sin los que están dentro de otro de la lista: al
        mover un grupo sus piezas ya se mueven con él."""
        wanted = set(node_ids)
        found = []

        def visit(nodes: list[SceneNode]) -> None:
            for n in nodes:
                if n.id in wanted:
                    found.append(n)
                else:
                    visit(n.children)

        visit(self.roots)
        return found

    def editable(self, node_ids) -> list[SceneNode]:
        """Como :meth:`topmost`, pero sin lo bloqueado. Un grupo con alguna pieza
        bloqueada se reemplaza por sus partes libres."""
        found = []

        def visit(node: SceneNode) -> None:
            if node.locked:
                return
            if any(n.locked for n in node.walk()):
                for c in node.children:
                    visit(c)
            else:
                found.append(node)

        for node in self.topmost(node_ids):
            if not node.effective_locked():
                visit(node)
        return found

    def placements(self) -> dict[int, Placement]:
        """Copia de la colocación actual de todos los nodos."""
        return {n.id: replace(n.placement) for n in self.walk()}

    def set_placements(self, placements: dict[int, Placement]) -> None:
        for n in self.walk():
            if n.id in placements:
                n.placement = replace(placements[n.id])

    def bounds(self, t: float = 0.0, animated: bool = True) -> tuple[float, ...] | None:
        leaves = self.visible_leaves()
        if not leaves:
            return None
        return union_bounds([leaf.world_bounds(t, animated) for leaf in leaves])

    # ------------------------------------------------------------------ #
    # Edición
    # ------------------------------------------------------------------ #
    def add_on_ground(self, node: SceneNode) -> None:
        """Agrega ``node`` apoyado en el plano Z=0 y al lado (+X) de lo que ya
        hay, para que no se superponga."""
        b = np.asarray(node.raw_bounds(), float)
        size = b[1::2] - b[0::2]
        existing = self.bounds(animated=False) if self.roots else None
        if existing is None:
            target_min_x = -size[0] / 2.0
        else:
            gap = 0.1 * max(size.max(), (np.asarray(existing[1::2]) - existing[0::2]).max())
            target_min_x = existing[1] + gap
        node.placement = Placement(
            translation=(target_min_x - b[0], -(b[2] + b[3]) / 2.0, -b[4]),
        )
        node.parent = None
        self.roots.append(node)

    def remove(self, node: SceneNode) -> None:
        siblings = node.parent.children if node.parent else self.roots
        siblings.remove(node)
        if node.parent is not None and not node.parent.children:
            self.remove(node.parent)  # un grupo vacío no tiene sentido
        node.parent = None

    def duplicate(self, node: SceneNode, offset_x: float | None = None) -> SceneNode:
        """Copia el nodo (compartiendo la geometría) y la coloca al lado, o a
        ``offset_x`` de distancia."""
        clone = _clone(node)
        clone.name = f"{node.name} (copia)"
        siblings = node.parent.children if node.parent else self.roots
        if offset_x is None:
            offset_x = side_offset([node])
        tx, ty, tz = clone.placement.translation
        clone.placement.translation = (tx + offset_x, ty, tz)
        clone.parent = node.parent
        siblings.insert(siblings.index(node) + 1, clone)
        return clone

    # ------------------------------------------------------------------ #
    # Historial
    # ------------------------------------------------------------------ #
    def snapshot(self) -> tuple:
        """Copia comparable de la escena. La geometría no se copia: nunca se
        modifica, así que se comparte."""
        return tuple(_node_snapshot(r) for r in self.roots)

    @staticmethod
    def from_snapshot(snapshot: tuple) -> Scene:
        """Escena igual a la de :meth:`snapshot`, con los mismos ids."""
        return Scene([_node_from_snapshot(s) for s in snapshot])


def _node_snapshot(node: SceneNode) -> tuple:
    # El id va primero: al comparar, dos nodos distintos se descartan sin llegar
    # a comparar sus mallas.
    return (
        node.id, node.name, node.frames, replace(node.placement), replace(node.animation),
        node.color, node.visible, node.locked, tuple(_node_snapshot(c) for c in node.children),
    )


def _node_from_snapshot(snapshot: tuple) -> SceneNode:
    node_id, name, frames, placement, animation, color, visible, locked, children = snapshot
    node = SceneNode(name, frames=frames, placement=replace(placement),
                     animation=replace(animation), color=color, visible=visible,
                     locked=locked, id=node_id)
    for c in children:
        node.add_child(_node_from_snapshot(c))
    return node


def nodes_bounds(nodes: list[SceneNode]) -> tuple[float, ...]:
    """Caja que envuelve a todos los nodos, ya colocados y sin animación."""
    return union_bounds([n.world_bounds(animated=False) for n in nodes])


def frustum_touches(mesh: pv.PolyData, matrix: np.ndarray, corners: np.ndarray) -> bool:
    """Si alguna cara de ``mesh``, colocada con ``matrix``, está al menos en parte
    dentro del volumen que delimitan las 8 ``corners`` (homogéneas, en el orden de
    ``vtkExtractSelectedFrustum.CreateFrustum``)."""
    # Se lleva el volumen a las coordenadas de la malla en vez de copiar la malla.
    local = (np.linalg.inv(matrix) @ corners.T).T
    extract = vtk.vtkExtractSelectedFrustum()
    extract.CreateFrustum(local.ravel())
    if not extract.OverallBoundsTest(mesh.bounds):
        return False
    extract.SetInputData(mesh)
    extract.SetFieldType(vtk.vtkSelectionNode.CELL)
    extract.Update()
    return extract.GetOutput().GetNumberOfCells() > 0


def side_offset(nodes: list[SceneNode]) -> float:
    """Distancia en X para poner una copia de ``nodes`` al lado del original."""
    b = nodes_bounds(nodes)
    width = b[1] - b[0]
    return width * 1.1 if width > 0 else 1.0


def move_nodes(nodes: list[SceneNode], delta: np.ndarray) -> None:
    """Aplica a cada nodo la matriz ``delta``, en coordenadas de la escena.

    Los nodos no deben contenerse entre sí (ver :meth:`Scene.topmost`).
    """
    only_translation = np.allclose(delta[:3, :3], np.eye(3))
    for node in nodes:
        parent = node.parent.world_matrix(animated=False) if node.parent else np.eye(4)
        if only_translation:
            # Sin pasar por from_matrix: conserva los ángulos que escribió el usuario.
            step = np.linalg.inv(parent[:3, :3]) @ delta[:3, 3]
            moved = np.asarray(node.placement.translation, float) + step
            node.placement = replace(node.placement, translation=tuple(float(x) for x in moved))
        else:
            local = np.linalg.inv(parent) @ delta @ node.world_matrix(animated=False)
            node.placement = Placement.from_matrix(local, node.pivot())


def _clone(node: SceneNode) -> SceneNode:
    clone = SceneNode(
        name=node.name,
        frames=node.frames,  # la geometría no se modifica: se comparte
        placement=copy.deepcopy(node.placement),
        animation=copy.deepcopy(node.animation),
        color=node.color,
        visible=node.visible,
    )
    for c in node.children:
        clone.add_child(_clone(c))
    return clone


def node_from_pieces(name: str, pieces: list[tuple[str, pv.PolyData | list]]) -> SceneNode:
    """Nodo para un archivo: hoja si tiene una pieza, grupo si tiene varias.
    Una pieza que a su vez es una lista de piezas se agrega como subgrupo."""
    if len(pieces) == 1:
        return SceneNode(name, frames=[pieces[0][1]])
    group = SceneNode(name)
    for piece_name, mesh in pieces:
        if isinstance(mesh, list):
            group.add_child(node_from_pieces(piece_name, mesh))
        else:
            group.add_child(SceneNode(piece_name, frames=[mesh]))
    return group
