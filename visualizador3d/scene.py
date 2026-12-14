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
from dataclasses import dataclass, field

import numpy as np
import pyvista as pv

from .animation import (
    TransformSettings,
    Vec3,
    bounds_center,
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

    def local_matrix(self, t: float, animated: bool = True) -> np.ndarray:
        """Colocación del nodo respecto de su padre, más su animación propia
        (relativa a la colocación) si ``animated``."""
        pivot = self.pivot()
        placed = self.placement.matrix(pivot)
        if not animated or not self.animation.enabled:
            return placed
        placed_center = (placed @ np.append(pivot, 1.0))[:3]
        return transform_matrix(self.animation, placed_center, t) @ placed

    def world_matrix(self, t: float = 0.0, animated: bool = True) -> np.ndarray:
        m = self.local_matrix(t, animated)
        node = self.parent
        while node is not None:
            m = node.local_matrix(t, animated) @ m
            node = node.parent
        return m

    def world_bounds(self, t: float = 0.0, animated: bool = True) -> tuple[float, ...]:
        """Caja del nodo en la escena (la de un grupo incluye a sus hijos)."""
        if self.is_group:
            boxes = [c.world_bounds(t, animated) for c in self.children]
            return union_bounds(boxes) if boxes else (0, 0, 0, 0, 0, 0)
        return transform_bounds(
            union_bounds([f.bounds for f in self.frames]), self.world_matrix(t, animated)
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

    def duplicate(self, node: SceneNode) -> SceneNode:
        """Copia el nodo (compartiendo la geometría) y la coloca al lado."""
        clone = _clone(node)
        clone.name = f"{node.name} (copia)"
        siblings = node.parent.children if node.parent else self.roots
        b = node.world_bounds(animated=False)
        width = b[1] - b[0]
        tx, ty, tz = clone.placement.translation
        clone.placement.translation = (tx + width * 1.1 if width > 0 else tx + 1.0, ty, tz)
        clone.parent = node.parent
        siblings.insert(siblings.index(node) + 1, clone)
        return clone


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
