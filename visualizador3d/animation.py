"""Lógica de animación pura (sin GUI ni render).

Todas las funciones reciben un tiempo normalizado ``t`` en [0, 1] o un índice de
fotograma, y devuelven cámaras, matrices o índices. Así se pueden probar de
forma aislada y reutilizar tanto en la exportación como en la interfaz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

Vec3 = tuple[float, float, float]


class CameraMode(str, Enum):
    """Cómo se mueve la cámara durante la animación."""

    FIXED = "fija"  # se usa la vista actual del visor
    ROTATION = "rotacion"  # rotación 360° alrededor de un eje
    TRAJECTORY = "trayectoria"  # interpolación entre vistas capturadas


@dataclass(frozen=True)
class CameraPose:
    position: Vec3
    focal_point: Vec3
    view_up: Vec3


@dataclass
class RotationSettings:
    axis: str = "Z"  # "X", "Y" o "Z"
    turns: float = 1.0
    clockwise: bool = False
    elevation_deg: float = 20.0


@dataclass
class TransformSettings:
    enabled: bool = False
    scale_start: Vec3 = (1.0, 1.0, 1.0)
    scale_end: Vec3 = (1.0, 1.0, 1.0)
    translation_start: Vec3 = (0.0, 0.0, 0.0)
    translation_end: Vec3 = (0.0, 0.0, 0.0)
    rotation_start_deg: Vec3 = (0.0, 0.0, 0.0)
    rotation_end_deg: Vec3 = (0.0, 0.0, 0.0)


@dataclass
class AnimationConfig:
    fps: int = 24
    duration_s: float = 4.0
    width: int = 800
    height: int = 600
    background_color: str = "#ffffff"
    transparent_background: bool = False
    model_color: str = "#4a90d9"
    show_edges: bool = False
    loop_gif: bool = True
    camera_mode: CameraMode = CameraMode.FIXED
    rotation: RotationSettings = field(default_factory=RotationSettings)
    trajectory: list[CameraPose] = field(default_factory=list)
    # Colocación de las piezas en cada vista clave: {id de nodo: Placement}. Con
    # menos de 2 vistas las piezas se quedan donde están.
    piece_views: list[dict] = field(default_factory=list)
    transform: TransformSettings = field(default_factory=TransformSettings)

    @property
    def total_frames(self) -> int:
        return max(1, round(self.fps * self.duration_s))

    def validate(self) -> None:
        if self.fps <= 0:
            raise ValueError("Los FPS deben ser mayores que 0.")
        if self.duration_s <= 0:
            raise ValueError("La duración debe ser mayor que 0.")
        if self.width < 16 or self.height < 16:
            raise ValueError("La resolución mínima es 16x16 píxeles.")
        if self.camera_mode is CameraMode.TRAJECTORY and len(self.trajectory) < 2:
            raise ValueError("La trayectoria de cámara necesita al menos 2 vistas.")
        if self.camera_mode is CameraMode.ROTATION and self.rotation.axis not in AXES:
            raise ValueError(f"Eje de rotación inválido: {self.rotation.axis}")


AXES: dict[str, np.ndarray] = {
    "X": np.array([1.0, 0.0, 0.0]),
    "Y": np.array([0.0, 1.0, 0.0]),
    "Z": np.array([0.0, 0.0, 1.0]),
}


# --------------------------------------------------------------------------- #
# Tiempo
# --------------------------------------------------------------------------- #
def loop_time(frame: int, total_frames: int) -> float:
    """Tiempo para animaciones cíclicas: nunca llega a 1 (evita repetir el
    primer fotograma al final y el bucle queda continuo)."""
    return frame / total_frames


def linear_time(frame: int, total_frames: int) -> float:
    """Tiempo que recorre exactamente de 0 (primer fotograma) a 1 (último)."""
    if total_frames <= 1:
        return 0.0
    return frame / (total_frames - 1)


def sequence_index(frame: int, total_frames: int, n_items: int) -> int:
    """Índice del archivo de la secuencia que corresponde a ``frame``.

    La secuencia se estira para ocupar toda la duración del video: cada archivo
    se muestra durante ``total_frames / n_items`` fotogramas.
    """
    if n_items <= 0:
        raise ValueError("La secuencia está vacía.")
    idx = (frame * n_items) // total_frames
    return int(min(max(idx, 0), n_items - 1))


# --------------------------------------------------------------------------- #
# Cámara: rotación 360°
# --------------------------------------------------------------------------- #
def _perpendicular_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dos vectores unitarios ortogonales entre sí y a ``axis``."""
    helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(helper, axis)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    return u, v


def camera_distance(bounds: tuple[float, ...], view_angle_deg: float = 30.0) -> float:
    """Distancia para que una esfera que envuelve ``bounds`` quepa en la vista."""
    b = np.asarray(bounds, dtype=float)
    diag = np.linalg.norm(b[1::2] - b[0::2])
    radius = max(diag / 2.0, 1e-6)
    return radius / math.sin(math.radians(view_angle_deg / 2.0)) * 1.05


def closest_point_on_axis(origin, axis, ray_start, ray_dir) -> np.ndarray:
    """Punto de la recta ``origin + s·axis`` más cercano a un rayo (el cursor)."""
    axis = axis / np.linalg.norm(axis)
    ray = ray_dir / np.linalg.norm(ray_dir)
    cos = float(axis @ ray)
    # Si el eje apunta casi hacia la cámara el resultado se dispararía: se acota.
    sin2 = max(1.0 - cos * cos, 0.01)
    to_start = ray_start - origin
    return origin + axis * (float(to_start @ axis) - cos * float(to_start @ ray)) / sin2


def bounds_center(bounds: tuple[float, ...]) -> np.ndarray:
    b = np.asarray(bounds, dtype=float)
    return (b[0::2] + b[1::2]) / 2.0


def rotation_camera(
    bounds: tuple[float, ...],
    settings: RotationSettings,
    t: float,
    view_angle_deg: float = 30.0,
) -> CameraPose:
    """Cámara orbitando alrededor del centro de ``bounds``.

    El eje elegido actúa como "arriba"; la elevación inclina la cámara hacia él.
    """
    axis = AXES[settings.axis]
    u, v = _perpendicular_basis(axis)
    center = bounds_center(bounds)
    dist = camera_distance(bounds, view_angle_deg)

    sign = -1.0 if settings.clockwise else 1.0
    theta = sign * 2.0 * math.pi * settings.turns * t
    elev = math.radians(max(-89.0, min(89.0, settings.elevation_deg)))

    direction = math.cos(elev) * (math.cos(theta) * u + math.sin(theta) * v) + math.sin(elev) * axis
    position = center + dist * direction
    return CameraPose(tuple(position), tuple(center), tuple(axis))


# --------------------------------------------------------------------------- #
# Cámara: vistas estándar
# --------------------------------------------------------------------------- #
# nombre -> (dirección desde el objeto hacia la cámara, vector "arriba").
# Z es la vertical (el suelo es Z=0) y el frente mira hacia -Y.
STANDARD_VIEWS: dict[str, tuple[Vec3, Vec3]] = {
    "Frontal": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "Trasera": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "Lateral derecha": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "Lateral izquierda": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "Superior": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "Inferior": ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
    "Isométrica": ((1.0, -1.0, 1.0), (0.0, 0.0, 1.0)),
}


def standard_view_camera(name: str, focal_point: Vec3, distance: float) -> CameraPose:
    """Cámara de la vista estándar ``name`` mirando a ``focal_point``."""
    direction, up = STANDARD_VIEWS[name]
    focal = np.asarray(focal_point, float)
    position = focal + distance * _normalize(np.asarray(direction, float))
    return CameraPose(tuple(position), tuple(focal), up)


def is_standard_view(pose: CameraPose, name: str) -> bool:
    """Si ``pose`` conserva la orientación de la vista ``name`` (desplazar o
    acercar la cámara no la cambia; rotarla sí)."""
    direction, up = (_normalize(np.asarray(v, float)) for v in STANDARD_VIEWS[name])
    current = _normalize(np.asarray(pose.position, float) - np.asarray(pose.focal_point, float))
    # Solo importa la parte de "arriba" perpendicular a la dirección de vista.
    up = _normalize(up - (up @ direction) * direction)
    current_up = np.asarray(pose.view_up, float)
    current_up = _normalize(current_up - (current_up @ current) * current)
    return bool(np.allclose(current, direction, atol=1e-3)
                and np.allclose(current_up, up, atol=1e-3))


# --------------------------------------------------------------------------- #
# Cámara: trayectoria por vistas capturadas
# --------------------------------------------------------------------------- #
def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Interpolación esférica entre dos vectores unitarios."""
    a, b = _normalize(a), _normalize(b)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.9995:
        return _normalize(a + t * (b - a))
    if dot < -0.9995:
        # Vectores opuestos: girar por un eje perpendicular cualquiera.
        perp, _ = _perpendicular_basis(a)
        omega = math.pi * t
        return _normalize(math.cos(omega) * a + math.sin(omega) * perp)
    omega = math.acos(dot)
    so = math.sin(omega)
    return (math.sin((1 - t) * omega) / so) * a + (math.sin(t * omega) / so) * b


def _smoothstep(x: float) -> float:
    return x * x * (3.0 - 2.0 * x)


def interpolate_pose(a: CameraPose, b: CameraPose, t: float) -> CameraPose:
    """Interpola dos vistas orbitando alrededor del punto focal.

    El punto focal y la distancia se interpolan linealmente, y la dirección de
    la cámara y el vector "arriba" con slerp, así la cámara gira alrededor del
    objeto en vez de atravesarlo en línea recta.
    """
    fa, fb = np.asarray(a.focal_point, float), np.asarray(b.focal_point, float)
    oa = np.asarray(a.position, float) - fa
    ob = np.asarray(b.position, float) - fb
    da, db = np.linalg.norm(oa), np.linalg.norm(ob)

    focal = fa + t * (fb - fa)
    dist = da + t * (db - da)
    direction = slerp(oa, ob, t)
    position = focal + dist * direction

    up = slerp(np.asarray(a.view_up, float), np.asarray(b.view_up, float), t)
    # Mantener "arriba" perpendicular a la dirección de vista.
    up = _normalize(up - np.dot(up, direction) * direction)
    return CameraPose(tuple(position), tuple(focal), tuple(up))


def trajectory_camera(keyframes: list[CameraPose], t: float) -> CameraPose:
    """Recorre las vistas en orden, repartiendo el tiempo por igual entre
    tramos, con aceleración y frenado suaves en cada vista."""
    if len(keyframes) < 2:
        raise ValueError("La trayectoria necesita al menos 2 vistas.")
    i, local = keyframe_segment(len(keyframes), t)
    return interpolate_pose(keyframes[i], keyframes[i + 1], local)


def keyframe_segment(count: int, t: float) -> tuple[int, float]:
    """Tramo (entre las vistas ``i`` e ``i + 1``) y avance suavizado en él. Lo
    usan la cámara y las piezas, para que lleguen juntas a cada vista."""
    t = min(max(t, 0.0), 1.0)
    segments = count - 1
    scaled = t * segments
    i = min(int(scaled), segments - 1)
    return i, _smoothstep(scaled - i)


# --------------------------------------------------------------------------- #
# Transformación del objeto
# --------------------------------------------------------------------------- #
def _lerp3(a: Vec3, b: Vec3, t: float) -> np.ndarray:
    a_, b_ = np.asarray(a, float), np.asarray(b, float)
    return a_ + t * (b_ - a_)


def rotation_matrix_xyz(angles_deg: np.ndarray) -> np.ndarray:
    """Rotación 3x3: primero X, luego Y, luego Z (R = Rz · Ry · Rx)."""
    rx, ry, rz = np.radians(angles_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def interpolate_rotation(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Rotación 3x3 intermedia entre ``a`` y ``b``, por el giro más corto."""
    rel = a.T @ b
    angle = math.acos(max(-1.0, min(1.0, (np.trace(rel) - 1.0) / 2.0)))
    if angle < 1e-9:
        return b
    if math.pi - angle > 1e-4:
        axis = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]])
    else:  # media vuelta: la parte antisimétrica se anula; rel + I = 2·eje·ejeᵀ
        columns = rel + np.eye(3)
        axis = columns[:, int(np.argmax(np.linalg.norm(columns, axis=0)))]
    x, y, z = _normalize(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return a @ (np.eye(3) + math.sin(t * angle) * k + (1 - math.cos(t * angle)) * (k @ k))


def transform_matrix(settings: TransformSettings, center: np.ndarray, t: float) -> np.ndarray:
    """Matriz 4x4 que escala y rota el objeto respecto de su ``center`` y luego
    lo traslada. Los valores se interpolan linealmente de inicial a final."""
    if not settings.enabled:
        return np.eye(4)
    scale = _lerp3(settings.scale_start, settings.scale_end, t)
    trans = _lerp3(settings.translation_start, settings.translation_end, t)
    rot = _lerp3(settings.rotation_start_deg, settings.rotation_end_deg, t)

    c = np.asarray(center, float)
    linear = rotation_matrix_xyz(rot) @ np.diag(scale)
    m = np.eye(4)
    m[:3, :3] = linear
    m[:3, 3] = c + trans - linear @ c
    return m


def transform_bounds(bounds: tuple[float, ...], matrix: np.ndarray) -> tuple[float, ...]:
    """Caja envolvente alineada a ejes de ``bounds`` tras aplicar ``matrix``."""
    b = np.asarray(bounds, float)
    corners = np.array(
        [[x, y, z, 1.0] for x in b[0:2] for y in b[2:4] for z in b[4:6]]
    )
    moved = (matrix @ corners.T).T[:, :3]
    lo, hi = moved.min(axis=0), moved.max(axis=0)
    return (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])


def union_bounds(all_bounds: list[tuple[float, ...]]) -> tuple[float, ...]:
    arr = np.asarray(all_bounds, float)
    return (
        arr[:, 0].min(), arr[:, 1].max(),
        arr[:, 2].min(), arr[:, 3].max(),
        arr[:, 4].min(), arr[:, 5].max(),
    )
