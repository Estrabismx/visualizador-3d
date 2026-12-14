"""Renderizado fuera de pantalla y exportación a GIF, MP4 o WebM."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pyvista as pv

from .animation import (
    AnimationConfig,
    CameraMode,
    CameraPose,
    bounds_center,
    linear_time,
    loop_time,
    rotation_camera,
    sequence_index,
    trajectory_camera,
    transform_bounds,
    transform_matrix,
    union_bounds,
)
from .scene import Placement, Scene, placement_tracks, placements_at

# progress(fotogramas_hechos, total) -> False para cancelar
ProgressCallback = Callable[[int, int], bool]

OUTPUT_FORMATS = {".gif": "GIF", ".mp4": "MP4", ".webm": "WebM"}
# Formatos que admiten fondo transparente.
TRANSPARENT_FORMATS = {".gif", ".webm"}

# En el GIF un píxel es transparente u opaco: se corta en este nivel de alfa.
GIF_ALPHA_THRESHOLD = 128


class ExportCancelled(Exception):
    """El usuario canceló la exportación."""


def as_scene(scene) -> Scene:
    """Acepta una :class:`Scene` o una lista de mallas (modelo único o
    secuencia de fotogramas)."""
    if isinstance(scene, Scene):
        return scene
    return Scene.from_meshes(list(scene))


def apply_camera(plotter: pv.Plotter, pose: CameraPose) -> None:
    cam = plotter.camera
    cam.position = pose.position
    cam.focal_point = pose.focal_point
    cam.up = pose.view_up
    plotter.renderer.reset_camera_clipping_range()


class SceneAnimator:
    """Lleva una escena (plotter + un actor por pieza visible) al estado de un
    fotograma.

    La matriz de cada pieza es: transformación global de la escena ·
    colocación (fija, o la que corresponda entre las vistas clave) y animación
    propia de sus grupos · las de la pieza. Se usa
    para exportar y para la vista previa, así ambos muestran lo mismo.
    """

    SAMPLES = (0.0, 0.25, 0.5, 0.75, 1.0)

    def __init__(self, scene, config: AnimationConfig, fixed_camera: CameraPose | None = None) -> None:
        self.scene = as_scene(scene)
        if self.scene.is_empty:
            raise ValueError("No hay ningún modelo cargado (o todos están ocultos).")
        self.config = config
        self.fixed_camera = fixed_camera
        self.total = config.total_frames
        self.leaves = self.scene.visible_leaves()
        self.tracks = placement_tracks(config.piece_views) if len(config.piece_views) > 1 else {}
        self.center = bounds_center(self.scene.bounds(animated=False))
        self.bounds = self._animation_bounds()

    def global_matrix(self, t: float) -> np.ndarray:
        return transform_matrix(self.config.transform, self.center, t)

    def placements(self, t: float) -> dict[int, Placement]:
        """Colocación de las piezas que se mueven entre las vistas clave."""
        return placements_at(self.tracks, t)

    def _animation_bounds(self) -> tuple[float, ...]:
        """Caja que envuelve toda la escena durante la animación, para que la
        rotación 360° encuadre todo el recorrido."""
        boxes = []
        samples = set(self.SAMPLES)
        if self.tracks:  # las posiciones extremas están en las vistas clave
            last = len(self.config.piece_views) - 1
            samples |= {i / last for i in range(last + 1)}
        for t in sorted(samples):
            g, placed = self.global_matrix(t), self.placements(t)
            boxes += [transform_bounds(leaf.world_bounds(t, placements=placed), g)
                      for leaf in self.leaves]
        return union_bounds(boxes)

    def add_actors(self, plotter: pv.Plotter, show_edges: bool | None = None) -> dict[int, object]:
        """Crea un actor por pieza visible. Devuelve {id de nodo: actor}."""
        edges = self.config.show_edges if show_edges is None else show_edges
        actors = {}
        for leaf in self.leaves:
            actors[leaf.id] = plotter.add_mesh(
                leaf.frames[0],
                color=leaf.effective_color(self.config.model_color),
                show_edges=edges,
                name=f"pieza_{leaf.id}",
                reset_camera=False,
            )
        return actors

    def apply(self, plotter: pv.Plotter, actors: dict[int, object], frame: int) -> None:
        config, total = self.config, self.total
        frame = min(max(frame, 0), total - 1)
        t = linear_time(frame, total)
        g, placed = self.global_matrix(t), self.placements(t)

        for leaf in self.leaves:
            actor = actors.get(leaf.id)
            if actor is None:
                continue
            if leaf.is_sequence:
                mesh = leaf.frames[sequence_index(frame, total, len(leaf.frames))]
                mapper = actor.GetMapper()
                if mapper.GetInput() is not mesh:
                    mapper.SetInputData(mesh)
            actor.user_matrix = g @ leaf.world_matrix(t, placements=placed)

        if config.camera_mode is CameraMode.ROTATION:
            pose = rotation_camera(self.bounds, config.rotation, loop_time(frame, total), plotter.camera.view_angle)
            apply_camera(plotter, pose)
        elif config.camera_mode is CameraMode.TRAJECTORY:
            apply_camera(plotter, trajectory_camera(config.trajectory, t))
        elif self.fixed_camera is not None:
            apply_camera(plotter, self.fixed_camera)
        else:
            plotter.reset_camera(bounds=self.bounds)


def _offscreen_scene(animator: SceneAnimator):
    config = animator.config
    plotter = pv.Plotter(off_screen=True, window_size=[config.width, config.height])
    plotter.set_background(config.background_color)
    actors = animator.add_actors(plotter)
    return plotter, actors


def _grab(plotter: pv.Plotter, transparent: bool) -> np.ndarray:
    plotter.render()
    img = plotter.screenshot(transparent_background=transparent, return_img=True)
    channels = 4 if transparent else 3
    return np.ascontiguousarray(img[:, :, :channels])


def render_frames(
    scene,
    config: AnimationConfig,
    fixed_camera: CameraPose | None = None,
) -> Iterator[np.ndarray]:
    """Genera los fotogramas de la animación: arrays HxWx3 (RGB) o, con fondo
    transparente, HxWx4 (RGBA), de tipo uint8.

    ``scene`` es una :class:`Scene` o una lista de mallas (un modelo, o una
    secuencia). ``fixed_camera`` es la vista a usar en modo de cámara fija.
    """
    config.validate()
    animator = SceneAnimator(scene, config, fixed_camera)
    plotter, actors = _offscreen_scene(animator)
    try:
        for frame in range(animator.total):
            animator.apply(plotter, actors, frame)
            yield _grab(plotter, config.transparent_background)
    finally:
        plotter.close()


def render_single_frame(
    scene,
    config: AnimationConfig,
    frame: int,
    fixed_camera: CameraPose | None = None,
) -> np.ndarray:
    """Un único fotograma tal como saldría en la exportación (para miniaturas)."""
    config.validate()
    animator = SceneAnimator(scene, config, fixed_camera)
    plotter, actors = _offscreen_scene(animator)
    try:
        animator.apply(plotter, actors, frame)
        return _grab(plotter, config.transparent_background)
    finally:
        plotter.close()


def check_output(config: AnimationConfig, output_path: str | Path) -> str:
    """Valida la combinación formato/opciones. Devuelve la extensión."""
    ext = Path(output_path).suffix.lower()
    if ext not in OUTPUT_FORMATS:
        raise ValueError("La salida debe terminar en .gif, .mp4 o .webm")
    if config.transparent_background and ext not in TRANSPARENT_FORMATS:
        raise ValueError(
            f"El formato {OUTPUT_FORMATS[ext]} no admite fondo transparente. "
            "Usa GIF o WebM, o desactiva «Fondo transparente»."
        )
    if ext in (".mp4", ".webm") and (config.width % 2 or config.height % 2):
        raise ValueError(f"Para {OUTPUT_FORMATS[ext]} el ancho y el alto deben ser números pares.")
    return ext


def export_animation(
    scene,
    config: AnimationConfig,
    output_path: str | Path,
    fixed_camera: CameraPose | None = None,
    progress: ProgressCallback | None = None,
) -> Path:
    """Renderiza la animación y la guarda como GIF, MP4 o WebM según la extensión."""
    output_path = Path(output_path)
    ext = check_output(config, output_path)

    total = config.total_frames
    frames = render_frames(scene, config, fixed_camera)
    try:
        if ext == ".gif":
            _write_gif(frames, output_path, config, total, progress)
        else:
            _write_video(frames, output_path, config, total, progress, ext)
    except BaseException:
        frames.close()
        output_path.unlink(missing_ok=True)
        raise
    return output_path


def _report(progress: ProgressCallback | None, done: int, total: int) -> None:
    if progress is not None and progress(done, total) is False:
        raise ExportCancelled()


def _gif_frame(frame: np.ndarray):
    """Convierte un fotograma a imagen de paleta. Con canal alfa, el índice
    255 queda reservado para los píxeles transparentes."""
    from PIL import Image

    if frame.shape[2] == 3:
        return Image.fromarray(frame).quantize(colors=256, method=Image.Quantize.MEDIANCUT)

    rgb = Image.fromarray(frame[:, :, :3])
    img = rgb.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    idx = np.array(img)
    idx[frame[:, :, 3] < GIF_ALPHA_THRESHOLD] = 255
    out = Image.fromarray(idx, mode="P")
    palette = img.getpalette()[: 255 * 3]
    out.putpalette(palette + [0, 0, 0])
    out.info["transparency"] = 255
    return out


def _write_gif(frames, path: Path, config: AnimationConfig, total: int, progress) -> None:
    images = []
    for i, frame in enumerate(frames, start=1):
        images.append(_gif_frame(frame))
        _report(progress, i, total)

    save_kwargs = dict(
        save_all=True,
        append_images=images[1:],
        duration=max(10, round(1000 / config.fps)),
        optimize=False,
    )
    if config.transparent_background:
        # disposal=2 borra cada fotograma antes del siguiente; si no, las
        # zonas transparentes dejarían ver el fotograma anterior.
        save_kwargs.update(transparency=255, disposal=2)
    else:
        save_kwargs.update(disposal=1)
    # Sin la clave "loop" el GIF se reproduce una sola vez.
    if config.loop_gif:
        save_kwargs["loop"] = 0
    images[0].save(path, format="GIF", **save_kwargs)


def _write_video(frames, path: Path, config: AnimationConfig, total: int, progress, ext: str) -> None:
    import imageio.v2 as imageio

    if ext == ".mp4":
        kwargs = dict(codec="libx264", quality=8, pixelformat="yuv420p")
    else:
        kwargs = dict(
            codec="libvpx-vp9",
            pixelformat="yuva420p" if config.transparent_background else "yuv420p",
            quality=None,
            output_params=["-crf", "30", "-b:v", "0", "-row-mt", "1"],
        )
    writer = imageio.get_writer(
        str(path), format="FFMPEG", fps=config.fps, macro_block_size=1, **kwargs
    )
    try:
        for i, frame in enumerate(frames, start=1):
            writer.append_data(frame)
            _report(progress, i, total)
    finally:
        writer.close()
