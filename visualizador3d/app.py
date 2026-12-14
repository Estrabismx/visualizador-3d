"""Aplicación de escritorio (PySide6 + pyvistaqt)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_API", "pyside6")

import numpy as np
import pyvista as pv
import vtk
from pyvistaqt import QtInteractor
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .animation import (
    AnimationConfig,
    CameraMode,
    CameraPose,
    RotationSettings,
    TransformSettings,
    bounds_center,
    closest_point_on_axis,
)
from .exporter import (
    ExportCancelled,
    SceneAnimator,
    check_output,
    export_animation,
    render_single_frame,
)
from .loader import file_dialog_filter, list_sequence, load_mesh, load_pieces
from .scene import Placement, Scene, SceneNode, node_from_pieces

EMPTY_MESSAGE = (
    "No hay modelos cargados\n\n"
    "Usa «Agregar archivo…» o «Abrir carpeta de fotogramas…»"
)
HIDDEN_MESSAGE = "Todos los objetos están ocultos\n\nMárcalos en la lista de la escena"
THUMB_MAX_W, THUMB_MAX_H = 400, 260
NODE_ID_ROLE = Qt.UserRole + 1


def _fmt_vec(v) -> str:
    return "(" + ", ".join(f"{x:.2f}" for x in v) + ")"


def _is_dark(color: str) -> bool:
    c = QColor(color)
    return 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue() < 128


def _checkerboard(width: int, height: int, cell: int = 10) -> QPixmap:
    """Fondo de cuadros grises, el estándar para mostrar transparencia."""
    pix = QPixmap(width, height)
    pix.fill(QColor("#ffffff"))
    painter = QPainter(pix)
    for y in range(0, height, cell):
        for x in range(0, width, cell):
            if (x // cell + y // cell) % 2:
                painter.fillRect(x, y, cell, cell, QColor("#cccccc"))
    painter.end()
    return pix


def _array_to_pixmap(img: np.ndarray) -> QPixmap:
    h, w, ch = img.shape
    fmt = QImage.Format_RGBA8888 if ch == 4 else QImage.Format_RGB888
    qimg = QImage(img.data, w, h, ch * w, fmt).copy()
    if ch == 3:
        return QPixmap.fromImage(qimg)
    pix = _checkerboard(w, h)
    painter = QPainter(pix)
    painter.drawImage(0, 0, qimg)
    painter.end()
    return pix


class ColorButton(QPushButton):
    """Botón que muestra un color y abre un selector al pulsarlo."""

    def __init__(self, color: str, on_change=None):
        super().__init__()
        self._on_change = on_change
        self.setFixedWidth(80)
        self.set_color(color)
        self.clicked.connect(self._pick)

    def set_color(self, color: str) -> None:
        self.color = QColor(color).name()
        self.setStyleSheet(f"background-color: {self.color}; border: 1px solid #888;")

    def _pick(self) -> None:
        chosen = QColorDialog.getColor(QColor(self.color), self, "Elegir color")
        if chosen.isValid():
            self.set_color(chosen.name())
            if self._on_change:
                self._on_change()


class Vec3Row:
    """Tres spinboxes (X, Y, Z) en una fila de una grilla."""

    def __init__(self, grid: QGridLayout, row: int, col: int, default: float,
                 minimum: float, maximum: float, step: float, decimals: int = 2):
        self.boxes: list[QDoubleSpinBox] = []
        for i in range(3):
            box = QDoubleSpinBox()
            box.setRange(minimum, maximum)
            box.setDecimals(decimals)
            box.setSingleStep(step)
            box.setValue(default)
            box.setKeyboardTracking(False)
            grid.addWidget(box, row, col + i)
            self.boxes.append(box)

    def value(self) -> tuple[float, float, float]:
        return tuple(b.value() for b in self.boxes)  # type: ignore[return-value]

    def set_value(self, v) -> None:
        for b, x in zip(self.boxes, v):
            b.blockSignals(True)
            b.setValue(float(x))
            b.blockSignals(False)

    def connect(self, slot) -> None:
        for b in self.boxes:
            b.valueChanged.connect(slot)


TRANSFORM_ROWS = [
    ("Escala inicial", 1.0, 0.01, 100.0, 0.1),
    ("Escala final", 1.0, 0.01, 100.0, 0.1),
    ("Traslación inicial", 0.0, -1e5, 1e5, 0.1),
    ("Traslación final", 0.0, -1e5, 1e5, 0.1),
    ("Rotación inicial (°)", 0.0, -3600.0, 3600.0, 15.0),
    ("Rotación final (°)", 0.0, -3600.0, 3600.0, 15.0),
]


def _transform_grid(box: QGroupBox) -> list[Vec3Row]:
    grid = QGridLayout(box)
    for c, text in enumerate(["", "X", "Y", "Z"]):
        grid.addWidget(QLabel(f"<b>{text}</b>"), 0, c, alignment=Qt.AlignCenter)
    rows = []
    for r, (label, default, lo, hi, step) in enumerate(TRANSFORM_ROWS, start=1):
        grid.addWidget(QLabel(label), r, 0)
        rows.append(Vec3Row(grid, r, 1, default, lo, hi, step))
    return rows


def _settings_from_rows(enabled: bool, r: list[Vec3Row]) -> TransformSettings:
    return TransformSettings(
        enabled=enabled,
        scale_start=r[0].value(), scale_end=r[1].value(),
        translation_start=r[2].value(), translation_end=r[3].value(),
        rotation_start_deg=r[4].value(), rotation_end_deg=r[5].value(),
    )


def _rows_from_settings(s: TransformSettings, r: list[Vec3Row]) -> None:
    for row, v in zip(r, (s.scale_start, s.scale_end, s.translation_start, s.translation_end,
                          s.rotation_start_deg, s.rotation_end_deg)):
        row.set_value(v)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Visualizador 3D: exportar GIF y video")
        self.resize(1450, 900)

        self.scene = Scene()
        self.actors: dict[int, object] = {}  # id de pieza -> actor del visor
        self.selected_id: int | None = None
        self.trajectory: list[CameraPose] = []
        # Control para mover/rotar con el mouse sobre el objeto seleccionado.
        self.gizmo = None
        self.gizmo_rest: dict[int, np.ndarray] = {}
        # Vista previa: mientras está activa, el visor muestra un fotograma de la
        # animación y se guarda la vista libre del usuario para restaurarla.
        self.preview_active = False
        self.saved_camera: CameraPose | None = None
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._play_tick)
        self.thumb_timer = QTimer(self)
        self.thumb_timer.setSingleShot(True)
        self.thumb_timer.setInterval(250)
        self.thumb_timer.timeout.connect(self._update_thumbnail)

        splitter = QSplitter(Qt.Horizontal)
        self.viewer = QtInteractor(splitter)
        self.viewer.set_background("#ffffff")
        self.viewer.add_axes()
        splitter.addWidget(self.viewer.interactor)
        # Clic (sin arrastrar) sobre una pieza del visor: la selecciona.
        self._press_pos = None
        self.viewer.interactor.installEventFilter(self)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.addWidget(self._build_scene_group())
        layout.addWidget(self._build_object_group())
        layout.addWidget(self._build_appearance_group())
        layout.addWidget(self._build_camera_group())
        layout.addWidget(self._build_transform_group())
        layout.addWidget(self._build_preview_group())
        layout.addWidget(self._build_export_group())
        layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        panel_width = panel.sizeHint().width() + scroll.verticalScrollBar().sizeHint().width() + 4
        scroll.setMinimumWidth(panel_width)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setCollapsible(1, False)
        splitter.setSizes([self.width() - panel_width, panel_width])
        self.setCentralWidget(splitter)

        self._update_camera_widgets()
        self._connect_settings_signals()
        # Actualiza la miniatura en modo de cámara fija al soltar el mouse.
        self.viewer.iren.add_observer("EndInteractionEvent", lambda *_: self._schedule_thumbnail())
        self._rebuild_viewer()
        self._refresh_tree()

    # ------------------------------------------------------------------ #
    # Construcción del panel
    # ------------------------------------------------------------------ #
    def _build_scene_group(self) -> QGroupBox:
        box = QGroupBox("1. Escena")
        lay = QVBoxLayout(box)
        row = QHBoxLayout()
        btn_file = QPushButton("Agregar archivo…")
        btn_file.setToolTip("Agrega un modelo a la escena, apoyado en el suelo y al lado de lo que ya hay")
        btn_file.clicked.connect(self._add_file)
        btn_folder = QPushButton("Abrir carpeta de fotogramas…")
        btn_folder.setToolTip("Reemplaza la escena por una secuencia de fotogramas")
        btn_folder.clicked.connect(self._open_sequence)
        row.addWidget(btn_file)
        row.addWidget(btn_folder)
        lay.addLayout(row)

        self.model_info = QLabel()
        self.model_info.setWordWrap(True)
        lay.addWidget(self.model_info)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Objetos (casilla = visible)"])
        self.tree.setMinimumHeight(150)
        self.tree.itemChanged.connect(self._on_tree_item_changed)
        self.tree.itemSelectionChanged.connect(self._on_tree_selection)
        lay.addWidget(self.tree)
        hint = QLabel("Haz clic en una pieza, en el visor o en la lista, para moverla por separado. "
                      "Selecciona el grupo en la lista para mover todo junto.")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        btns = QHBoxLayout()
        self.duplicate_btn = QPushButton("Duplicar")
        self.duplicate_btn.clicked.connect(self._duplicate_selected)
        self.delete_btn = QPushButton("Eliminar")
        self.delete_btn.clicked.connect(self._delete_selected)
        self.clear_btn = QPushButton("Vaciar escena")
        self.clear_btn.clicked.connect(self._clear_scene)
        for b in (self.duplicate_btn, self.delete_btn, self.clear_btn):
            btns.addWidget(b)
        lay.addLayout(btns)
        return box

    def _build_object_group(self) -> QGroupBox:
        box = QGroupBox("2. Objeto seleccionado")
        self.object_box = box
        lay = QVBoxLayout(box)
        self.object_name = QLabel()
        self.object_name.setWordWrap(True)
        lay.addWidget(self.object_name)

        self.gizmo_check = QCheckBox("Mover y rotar con el mouse (flechas y anillos en el visor)")
        self.gizmo_check.setChecked(True)
        self.gizmo_check.toggled.connect(lambda *_: self._attach_gizmo())
        lay.addWidget(self.gizmo_check)

        grid = QGridLayout()
        for c, text in enumerate(["", "X", "Y", "Z"]):
            grid.addWidget(QLabel(f"<b>{text}</b>"), 0, c, alignment=Qt.AlignCenter)
        grid.addWidget(QLabel("Posición"), 1, 0)
        self.pos_row = Vec3Row(grid, 1, 1, 0.0, -1e5, 1e5, 0.1)
        grid.addWidget(QLabel("Rotación (°)"), 2, 0)
        self.rot_row = Vec3Row(grid, 2, 1, 0.0, -3600.0, 3600.0, 15.0)
        grid.addWidget(QLabel("Escala"), 3, 0)
        self.scale_row = Vec3Row(grid, 3, 1, 1.0, 0.01, 100.0, 0.1)
        for r in (self.pos_row, self.rot_row, self.scale_row):
            r.connect(self._on_placement_edited)
        lay.addLayout(grid)

        color_row = QHBoxLayout()
        color_row.addWidget(QLabel("Color:"))
        self.node_color = ColorButton("#4a90d9", self._on_node_color_picked)
        color_row.addWidget(self.node_color)
        self.inherit_color_btn = QPushButton("Usar color heredado")
        self.inherit_color_btn.setToolTip("Quita el color propio: usa el del grupo o el color por defecto")
        self.inherit_color_btn.clicked.connect(self._on_node_color_reset)
        color_row.addWidget(self.inherit_color_btn)
        color_row.addStretch()
        lay.addLayout(color_row)

        anim = QGroupBox("Animación propia (se suma a su posición: inicial → final)")
        anim.setCheckable(True)
        anim.setChecked(False)
        anim.toggled.connect(self._on_node_anim_edited)
        self.node_anim_box = anim
        self.node_anim_rows = _transform_grid(anim)
        for r in self.node_anim_rows:
            r.connect(self._on_node_anim_edited)
        lay.addWidget(anim)
        return box

    def _build_appearance_group(self) -> QGroupBox:
        box = QGroupBox("3. Apariencia")
        form = QFormLayout(box)
        self.bg_color = ColorButton("#ffffff", self._rebuild_viewer)
        self.model_color = ColorButton("#4a90d9", self._rebuild_viewer)
        self.show_edges = QCheckBox("Mostrar bordes de la malla")
        self.show_edges.toggled.connect(self._rebuild_viewer)
        self.transparent_bg = QCheckBox("Fondo transparente (solo GIF y WebM)")
        self.transparent_bg.toggled.connect(lambda on: self.bg_color.setEnabled(not on))
        self.show_ground = QCheckBox("Mostrar suelo en el visor (no se exporta)")
        self.show_ground.setChecked(True)
        self.show_ground.toggled.connect(self._update_ground)
        form.addRow("Fondo:", self.bg_color)
        form.addRow(self.transparent_bg)
        form.addRow("Color por defecto:", self.model_color)
        form.addRow(self.show_edges)
        form.addRow(self.show_ground)
        return box

    def _build_camera_group(self) -> QGroupBox:
        box = QGroupBox("4. Cámara")
        lay = QVBoxLayout(box)

        self.cam_fixed = QRadioButton("Fija (usa la vista actual del visor)")
        self.cam_rotation = QRadioButton("Rotación 360°")
        self.cam_trajectory = QRadioButton("Trayectoria (vistas capturadas)")
        self.cam_fixed.setChecked(True)
        group = QButtonGroup(box)
        for b in (self.cam_fixed, self.cam_rotation, self.cam_trajectory):
            group.addButton(b)
            b.toggled.connect(self._update_camera_widgets)
            lay.addWidget(b)

        # Rotación
        self.rotation_box = QWidget()
        form = QFormLayout(self.rotation_box)
        form.setContentsMargins(20, 0, 0, 0)
        self.rot_axis = QComboBox()
        self.rot_axis.addItems(["Z", "Y", "X"])
        self.rot_turns = QDoubleSpinBox()
        self.rot_turns.setRange(0.1, 20.0)
        self.rot_turns.setSingleStep(0.5)
        self.rot_turns.setValue(1.0)
        self.rot_direction = QComboBox()
        self.rot_direction.addItems(["Antihorario", "Horario"])
        self.rot_elevation = QDoubleSpinBox()
        self.rot_elevation.setRange(-89.0, 89.0)
        self.rot_elevation.setSuffix("°")
        self.rot_elevation.setValue(20.0)
        form.addRow("Eje:", self.rot_axis)
        form.addRow("Vueltas:", self.rot_turns)
        form.addRow("Sentido:", self.rot_direction)
        form.addRow("Elevación:", self.rot_elevation)
        lay.addWidget(self.rotation_box)

        # Trayectoria
        self.trajectory_box = QWidget()
        tlay = QVBoxLayout(self.trajectory_box)
        tlay.setContentsMargins(20, 0, 0, 0)
        tlay.addWidget(QLabel(
            "Mueve la cámara con el mouse y pulsa «Agregar vista». "
            "Doble clic en una vista para ir a ella."
        ))
        self.keyframe_list = QListWidget()
        self.keyframe_list.setMaximumHeight(130)
        self.keyframe_list.itemDoubleClicked.connect(self._go_to_keyframe)
        tlay.addWidget(self.keyframe_list)
        btns = QGridLayout()
        for i, (text, slot) in enumerate([
            ("Agregar vista", self._add_keyframe),
            ("Eliminar", self._remove_keyframe),
            ("Subir", lambda: self._move_keyframe(-1)),
            ("Bajar", lambda: self._move_keyframe(1)),
            ("Limpiar", self._clear_keyframes),
        ]):
            b = QPushButton(text)
            b.clicked.connect(slot)
            btns.addWidget(b, i // 3, i % 3)
        tlay.addLayout(btns)
        lay.addWidget(self.trajectory_box)
        return box

    def _build_transform_group(self) -> QGroupBox:
        box = QGroupBox("5. Transformación de toda la escena (inicial → final)")
        box.setCheckable(True)
        box.setChecked(False)
        self.transform_box = box
        self.transform_rows = _transform_grid(box)
        return box

    def _build_preview_group(self) -> QGroupBox:
        box = QGroupBox("6. Vista previa")
        self.preview_box = box
        lay = QVBoxLayout(box)

        controls = QHBoxLayout()
        self.play_btn = QPushButton("▶ Reproducir")
        self.play_btn.clicked.connect(self._toggle_play)
        stop_btn = QPushButton("⏹ Detener")
        stop_btn.setToolTip("Detiene la vista previa y vuelve a la vista libre del visor")
        stop_btn.clicked.connect(self._stop_preview)
        controls.addWidget(self.play_btn)
        controls.addWidget(stop_btn)
        lay.addLayout(controls)

        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.valueChanged.connect(self._show_frame)
        lay.addWidget(self.frame_slider)
        self.frame_label = QLabel("Fotograma 1 de 1")
        lay.addWidget(self.frame_label)

        lay.addWidget(QLabel("Fotograma exportado (resolución, colores y fondo finales):"))
        self.thumbnail = QLabel()
        self.thumbnail.setAlignment(Qt.AlignCenter)
        self.thumbnail.setMinimumHeight(120)
        self.thumbnail.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.thumbnail.setStyleSheet("border: 1px solid #888;")
        lay.addWidget(self.thumbnail)
        return box

    def _build_export_group(self) -> QGroupBox:
        box = QGroupBox("7. Exportación")
        form = QFormLayout(box)
        self.fps = QSpinBox()
        self.fps.setRange(1, 120)
        self.fps.setValue(24)
        self.duration = QDoubleSpinBox()
        self.duration.setRange(0.1, 600.0)
        self.duration.setSuffix(" s")
        self.duration.setValue(4.0)
        self.width_box = QSpinBox()
        self.width_box.setRange(16, 7680)
        self.width_box.setSingleStep(2)
        self.width_box.setValue(800)
        self.height_box = QSpinBox()
        self.height_box.setRange(16, 4320)
        self.height_box.setSingleStep(2)
        self.height_box.setValue(600)
        res = QHBoxLayout()
        res.addWidget(self.width_box)
        res.addWidget(QLabel("×"))
        res.addWidget(self.height_box)
        self.loop_gif = QCheckBox("Repetir GIF en bucle")
        self.loop_gif.setChecked(True)

        self.export_btn = QPushButton("Exportar GIF / MP4 / WebM…")
        self.export_btn.setMinimumHeight(36)
        self.export_btn.clicked.connect(self._export)

        form.addRow("FPS:", self.fps)
        form.addRow("Duración:", self.duration)
        form.addRow("Resolución:", res)
        form.addRow(self.loop_gif)
        form.addRow(self.export_btn)
        return box

    def _connect_settings_signals(self) -> None:
        """Cualquier cambio de configuración actualiza la vista previa."""
        for w in (self.fps, self.width_box, self.height_box):
            w.valueChanged.connect(self._on_settings_changed)
        for w in (self.duration, self.rot_turns, self.rot_elevation):
            w.valueChanged.connect(self._on_settings_changed)
        for w in (self.rot_axis, self.rot_direction):
            w.currentIndexChanged.connect(self._on_settings_changed)
        for w in (self.cam_fixed, self.cam_rotation, self.cam_trajectory, self.transform_box,
                  self.transparent_bg):
            w.toggled.connect(self._on_settings_changed)
        for row in self.transform_rows:
            row.connect(self._on_settings_changed)

    # ------------------------------------------------------------------ #
    # Escena: carga y edición
    # ------------------------------------------------------------------ #
    def _add_file(self) -> None:
        if self.scene.has_sequence:
            answer = QMessageBox.question(
                self, "Reemplazar secuencia",
                "La escena tiene una secuencia de fotogramas, que no se puede combinar con "
                "otros objetos.\n¿Quitar la secuencia y agregar el archivo?",
            )
            if answer != QMessageBox.Yes:
                return
        path, _ = QFileDialog.getOpenFileName(self, "Agregar modelo 3D", "", file_dialog_filter())
        if not path:
            return
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            pieces = load_pieces(path)
        except Exception as exc:  # noqa: BLE001
            self._error("No se pudo abrir el modelo", exc)
            return
        finally:
            QApplication.restoreOverrideCursor()

        self._stop_preview()
        if self.scene.has_sequence:
            self.scene = Scene()
        node = node_from_pieces(Path(path).stem, pieces)
        self.scene.add_on_ground(node)
        self._scene_changed(select=node.id, reset_camera=True)

    def _open_sequence(self) -> None:
        if self.scene.roots:
            answer = QMessageBox.question(
                self, "Reemplazar escena",
                "Abrir una carpeta de fotogramas reemplaza todos los objetos de la escena. ¿Continuar?",
            )
            if answer != QMessageBox.Yes:
                return
        folder = QFileDialog.getExistingDirectory(self, "Carpeta con los fotogramas")
        if not folder:
            return
        try:
            files = list_sequence(folder)
        except Exception as exc:  # noqa: BLE001
            self._error("No se pudo leer la carpeta", exc)
            return

        dlg = QProgressDialog("Cargando fotogramas…", "Cancelar", 0, len(files), self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        meshes = []
        for i, f in enumerate(files):
            dlg.setValue(i)
            dlg.setLabelText(f"Cargando {f.name} ({i + 1}/{len(files)})")
            QApplication.processEvents()
            if dlg.wasCanceled():
                return
            try:
                meshes.append(load_mesh(f))
            except Exception as exc:  # noqa: BLE001
                dlg.close()
                self._error(f"No se pudo abrir {f.name}", exc)
                return
        dlg.setValue(len(files))

        self._stop_preview()
        self.scene = Scene()
        node = SceneNode(f"{Path(folder).name} ({len(files)} fotogramas)", frames=meshes)
        self.scene.add_on_ground(node)
        self._clear_keyframes()
        self._scene_changed(select=node.id, reset_camera=True)

    def _clear_scene(self) -> None:
        if not self.scene.roots:
            return
        answer = QMessageBox.question(self, "Vaciar escena", "¿Quitar todos los objetos de la escena?")
        if answer != QMessageBox.Yes:
            return
        self._stop_preview()
        self.scene = Scene()
        self._clear_keyframes()
        self._scene_changed(select=None)

    def _selected_node(self) -> SceneNode | None:
        return self.scene.find(self.selected_id) if self.selected_id is not None else None

    def _duplicate_selected(self) -> None:
        node = self._selected_node()
        if node is None or node.is_sequence:
            return
        self._stop_preview()
        clone = self.scene.duplicate(node)
        self._scene_changed(select=clone.id)

    def _delete_selected(self) -> None:
        node = self._selected_node()
        if node is None:
            return
        self._stop_preview()
        parent = node.parent
        self.scene.remove(node)
        still_there = parent is not None and self.scene.find(parent.id) is not None
        self._scene_changed(select=parent.id if still_there else None)

    def _scene_changed(self, select: int | None = None, reset_camera: bool = False) -> None:
        """Tras cambiar la estructura de la escena: redibuja todo."""
        self.selected_id = select
        self._rebuild_viewer()
        self._refresh_tree()
        if reset_camera and not self.scene.is_empty:
            self.viewer.reset_camera(bounds=self.scene.bounds(animated=False))
            self.viewer.render()

    # ------------------------------------------------------------------ #
    # Lista de objetos (árbol)
    # ------------------------------------------------------------------ #
    def _refresh_tree(self) -> None:
        self.tree.blockSignals(True)
        self.tree.clear()

        def add(node: SceneNode, parent_item) -> None:
            label = node.name
            if node.is_group:
                label += f"  [{len(node.children)} piezas]"
            item = QTreeWidgetItem([label])
            item.setData(0, NODE_ID_ROLE, node.id)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(0, Qt.Checked if node.visible else Qt.Unchecked)
            if parent_item is None:
                self.tree.addTopLevelItem(item)
            else:
                parent_item.addChild(item)
            for c in node.children:
                add(c, item)
            item.setExpanded(True)
            if node.id == self.selected_id:
                item.setSelected(True)
                self.tree.setCurrentItem(item)

        for root in self.scene.roots:
            add(root, None)
        self.tree.blockSignals(False)
        self._update_object_editor()
        self._update_scene_info()

    def _on_tree_item_changed(self, item: QTreeWidgetItem, _col: int) -> None:
        node = self.scene.find(item.data(0, NODE_ID_ROLE))
        if node is None:
            return
        node.visible = item.checkState(0) == Qt.Checked
        self._rebuild_viewer()
        self._update_scene_info()

    def _on_tree_selection(self) -> None:
        items = self.tree.selectedItems()
        self.selected_id = items[0].data(0, NODE_ID_ROLE) if items else None
        self._update_object_editor()
        self._attach_gizmo()

    def _update_scene_info(self) -> None:
        leaves = self.scene.all_leaves()
        if not leaves:
            text, warn = "Ningún modelo cargado", True
        elif self.scene.is_empty:
            text, warn = "Todos los objetos están ocultos", True
        else:
            text = f"{len(self.scene.roots)} objeto(s), {len(leaves)} pieza(s)"
            if self.scene.has_sequence:
                text = f"Secuencia de {len(leaves[0].frames)} fotogramas"
            warn = False
        self.model_info.setText(text)
        self.model_info.setStyleSheet("color: #d9534f; font-weight: bold;" if warn else "")
        self.clear_btn.setEnabled(bool(self.scene.roots))

    # ------------------------------------------------------------------ #
    # Editor del objeto seleccionado
    # ------------------------------------------------------------------ #
    def _update_object_editor(self) -> None:
        node = self._selected_node()
        self.object_box.setEnabled(node is not None)
        self.duplicate_btn.setEnabled(node is not None and not node.is_sequence)
        self.delete_btn.setEnabled(node is not None)
        if node is None:
            self.object_name.setText("Selecciona un objeto o una pieza en la lista.")
            return
        kind = "Grupo de piezas" if node.is_group else (
            "Secuencia de fotogramas" if node.is_sequence else "Pieza" if node.parent else "Objeto")
        self.object_name.setText(f"<b>{node.name}</b> — {kind}")
        p = node.placement
        self.pos_row.set_value(p.translation)
        self.rot_row.set_value(p.rotation_deg)
        self.scale_row.set_value(p.scale)
        self.node_color.set_color(node.effective_color(self.model_color.color))
        self.inherit_color_btn.setEnabled(node.color is not None)
        self.node_anim_box.blockSignals(True)
        self.node_anim_box.setChecked(node.animation.enabled)
        self.node_anim_box.blockSignals(False)
        _rows_from_settings(node.animation, self.node_anim_rows)

    def _on_placement_edited(self, *_) -> None:
        node = self._selected_node()
        if node is None:
            return
        node.placement = Placement(self.pos_row.value(), self.rot_row.value(), self.scale_row.value())
        self._placement_changed()

    def _on_node_anim_edited(self, *_) -> None:
        node = self._selected_node()
        if node is None:
            return
        node.animation = _settings_from_rows(self.node_anim_box.isChecked(), self.node_anim_rows)
        self._on_settings_changed()

    def _on_node_color_picked(self) -> None:
        node = self._selected_node()
        if node is not None:
            node.color = self.node_color.color
            self._rebuild_viewer()
            self._update_object_editor()

    def _on_node_color_reset(self) -> None:
        node = self._selected_node()
        if node is not None:
            node.color = None
            self._rebuild_viewer()
            self._update_object_editor()

    # ------------------------------------------------------------------ #
    # Visor
    # ------------------------------------------------------------------ #
    def _rebuild_viewer(self, *_) -> None:
        """Vuelve a crear los actores de todas las piezas visibles."""
        self._detach_gizmo()
        for leaf_id in list(self.actors):
            self.viewer.remove_actor(f"pieza_{leaf_id}")
        self.actors.clear()
        self.viewer.set_background(self.bg_color.color)
        self.viewer.remove_actor("sin_modelos")

        for leaf in self.scene.visible_leaves():
            self.actors[leaf.id] = self.viewer.add_mesh(
                leaf.frames[0],
                color=leaf.effective_color(self.model_color.color),
                show_edges=self.show_edges.isChecked(),
                name=f"pieza_{leaf.id}",
                reset_camera=False,
            )

        loaded = not self.scene.is_empty
        if not loaded:
            message = HIDDEN_MESSAGE if self.scene.roots else EMPTY_MESSAGE
            text = self.viewer.add_text(
                message, position=(0.5, 0.5), viewport=True, font_size=14,
                color="#bbbbbb" if _is_dark(self.bg_color.color) else "#777777",
                name="sin_modelos",
            )
            prop = text.GetTextProperty()
            prop.SetJustificationToCentered()
            prop.SetVerticalJustificationToCentered()

        self.export_btn.setEnabled(loaded)
        self.preview_box.setEnabled(loaded)
        if loaded and self.preview_active:
            self._show_frame(self.frame_slider.value())
        else:
            self._apply_rest_matrices()
        self._on_settings_changed()

    def _apply_rest_matrices(self) -> None:
        """Muestra la escena colocada (sin animación)."""
        for leaf in self.scene.visible_leaves():
            actor = self.actors.get(leaf.id)
            if actor is not None:
                actor.GetMapper().SetInputData(leaf.frames[0])
                actor.user_matrix = leaf.world_matrix(animated=False)
        self._update_ground()
        self._attach_gizmo()
        self.viewer.render()

    def _placement_changed(self) -> None:
        if self.preview_active:
            self._show_frame(self.frame_slider.value())
        else:
            self._apply_rest_matrices()
        self._schedule_thumbnail()

    def _update_ground(self, *_) -> None:
        self.viewer.remove_actor("suelo")
        bounds = self.scene.bounds(animated=False)
        if not self.show_ground.isChecked() or bounds is None:
            self.viewer.render()
            return
        b = np.asarray(bounds)
        size = max(b[1] - b[0], b[3] - b[2], 1e-3) * 1.6
        cx, cy = (b[0] + b[1]) / 2, (b[2] + b[3]) / 2
        plane = pv.Plane(center=(cx, cy, 0.0), direction=(0, 0, 1), i_size=size, j_size=size,
                         i_resolution=20, j_resolution=20)
        self.viewer.add_mesh(
            plane, style="wireframe", color="#999999", opacity=0.35,
            name="suelo", pickable=False, reset_camera=False,
        )
        self.viewer.render()

    # ------------------------------------------------------------------ #
    # Seleccionar con un clic en el visor
    # ------------------------------------------------------------------ #
    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            self._press_pos = event.position()
            # Sobre una flecha o anillo, hasta un arrastre corto es mover la pieza.
            on_gizmo = self.gizmo is not None and self.gizmo._selected_actor is not None
            self._click_slack = 1 if on_gizmo else QApplication.startDragDistance()
        elif (event.type() == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton
              and self._press_pos is not None):
            moved = (event.position() - self._press_pos).manhattanLength()
            pos, self._press_pos = event.position(), None
            if moved <= self._click_slack:
                # Después de que VTK termine de procesar el clic.
                QTimer.singleShot(0, lambda: self._select_at(pos.x(), pos.y()))
        return super().eventFilter(obj, event)

    def _select_at(self, x: float, y: float) -> None:
        """Selecciona la pieza visible en ese punto; en el vacío no hace nada."""
        if self.preview_active or not self.actors:
            return
        widget = self.viewer.interactor
        ratio = widget.devicePixelRatioF()
        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.001)
        picker.PickFromListOn()
        for actor in self.actors.values():
            picker.AddPickList(actor)
        picker.Pick(x * ratio, (widget.height() - 1 - y) * ratio, 0, self.viewer.renderer)
        picked = picker.GetActor()
        for leaf_id, actor in self.actors.items():
            if actor is picked:
                self._select_node(leaf_id)
                return

    def _select_node(self, node_id: int) -> None:
        pending = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        while pending:
            item = pending.pop()
            if item.data(0, NODE_ID_ROLE) == node_id:
                self.tree.setCurrentItem(item)  # actualiza el editor y las flechas
                self.tree.scrollToItem(item)
                return
            pending.extend(item.child(i) for i in range(item.childCount()))

    # ------------------------------------------------------------------ #
    # Mover/rotar con el mouse
    # ------------------------------------------------------------------ #
    def _detach_gizmo(self) -> None:
        if self.gizmo is not None:
            self.gizmo.remove()
            self.gizmo = None
        self.viewer.remove_actor("seleccion")
        self.gizmo_rest.clear()

    def _attach_gizmo(self) -> None:
        """Muestra un recuadro y el control de mover/rotar en el objeto
        seleccionado (no durante la vista previa)."""
        self._detach_gizmo()
        node = self._selected_node()
        if node is None or self.preview_active or not node.effective_visible():
            self.viewer.render()
            return
        leaves = [leaf for leaf in node.leaves() if leaf.id in self.actors]
        if not leaves:
            return
        bounds = node.world_bounds(animated=False)
        outline = self.viewer.add_mesh(
            pv.Box(bounds=bounds).outline(), color="#f0ad4e", line_width=2,
            name="seleccion", pickable=False, reset_camera=False,
        )
        if self.gizmo_check.isChecked():
            outline.user_matrix = np.eye(4)
            self.gizmo_rest = {leaf.id: leaf.world_matrix(animated=False) for leaf in leaves}
            # Flechas que sobresalen del objeto y, en piezas pequeñas de un
            # conjunto grande, con un tamaño mínimo para poder agarrarlas.
            def diagonal(b) -> float:
                b = np.asarray(b, float)
                return float(np.linalg.norm(b[1::2] - b[0::2]))

            scene_size = diagonal(self.scene.bounds(animated=False))
            scale = max(0.6, 0.15 * scene_size / max(diagonal(bounds), 1e-9))
            self.gizmo = self.viewer.add_affine_transform_widget(
                outline,
                origin=tuple(bounds_center(bounds)),
                scale=scale,
                line_radius=0.02,
                interact_callback=lambda *_: QTimer.singleShot(0, self._gizmo_drag),
                release_callback=lambda *_: QTimer.singleShot(0, self._gizmo_release),
            )
            # PyVista mueve según el tamaño del objeto e ignora la distancia de
            # la cámara: una pieza pequeña de un conjunto grande casi no se
            # movería. Se reemplaza para que la flecha siga al cursor.
            gizmo = self.gizmo
            gizmo._get_world_coord_trans = lambda iren: self._arrow_drag_point(gizmo, iren)
        self.viewer.render()

    def _arrow_drag_point(self, gizmo, interactor) -> np.ndarray:
        """Punto del eje de la flecha agarrada más cercano al cursor."""
        x, y = interactor.GetEventPosition()
        ren = self.viewer.renderer
        ends = []
        for depth in (0.0, 1.0):
            ren.SetDisplayPoint(x, y, depth)
            ren.DisplayToWorld()
            p = np.array(ren.GetWorldPoint())
            ends.append(p[:3] / p[3])
        origin = np.asarray(gizmo.origin, float)
        axis = np.asarray(gizmo.axes[gizmo._arrows.index(gizmo._selected_actor)], float)
        return closest_point_on_axis(origin, axis, ends[0], ends[1] - ends[0])

    def _gizmo_delta(self) -> np.ndarray | None:
        outline = self.viewer.actors.get("seleccion")
        return None if outline is None else np.asarray(outline.user_matrix)

    def _gizmo_drag(self) -> None:
        """Durante el arrastre: mueve las piezas junto con el recuadro."""
        delta = self._gizmo_delta()
        if delta is None:
            return
        for leaf_id, rest in self.gizmo_rest.items():
            actor = self.actors.get(leaf_id)
            if actor is not None:
                actor.user_matrix = delta @ rest
        self.viewer.render()

    def _gizmo_release(self) -> None:
        """Al soltar: guarda el movimiento en la colocación del objeto."""
        node = self._selected_node()
        delta = self._gizmo_delta()
        if node is None or delta is None or np.allclose(delta, np.eye(4)):
            return
        new_world = delta @ node.world_matrix(animated=False)
        parent_world = node.parent.world_matrix(animated=False) if node.parent else np.eye(4)
        local = np.linalg.inv(parent_world) @ new_world
        node.placement = Placement.from_matrix(local, node.pivot())
        self._update_object_editor()
        self._placement_changed()

    # ------------------------------------------------------------------ #
    # Vista previa
    # ------------------------------------------------------------------ #
    def _on_settings_changed(self, *_) -> None:
        if not hasattr(self, "frame_slider"):
            return  # aún construyendo la ventana
        total = self._build_config().total_frames
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, total - 1)
        self.frame_slider.blockSignals(False)
        if self.play_timer.isActive():
            self.play_timer.setInterval(max(1, round(1000 / self.fps.value())))
        if self.preview_active:
            self._show_frame(self.frame_slider.value())
        else:
            self._update_frame_label(self.frame_slider.value())
        self._schedule_thumbnail()

    def _user_camera(self) -> CameraPose:
        """La vista libre del usuario (la guardada si hay vista previa activa)."""
        return self.saved_camera if self.preview_active and self.saved_camera else self._current_pose()

    def _animator(self) -> SceneAnimator | None:
        config = self._build_config()
        try:
            config.validate()
            return SceneAnimator(self.scene, config, self._user_camera())
        except ValueError as exc:
            self.frame_label.setText(f"⚠ {exc}")
            return None

    def _update_frame_label(self, frame: int) -> None:
        total = self.frame_slider.maximum() + 1
        self.frame_label.setText(
            f"Fotograma {frame + 1} de {total}  ·  {frame / max(self.fps.value(), 1):.2f} s"
        )

    def _show_frame(self, frame: int) -> None:
        if self.scene.is_empty:
            return
        animator = self._animator()
        if animator is None:
            self._pause()
            return
        if not self.preview_active:
            self.saved_camera = self._current_pose()
            self.preview_active = True
            self._detach_gizmo()
        animator.apply(self.viewer, self.actors, frame)
        self.viewer.render()
        self._update_frame_label(frame)
        self._schedule_thumbnail()

    def _toggle_play(self) -> None:
        if self.play_timer.isActive():
            self._pause()
            return
        if self._animator() is None:
            return
        self.play_timer.start(max(1, round(1000 / self.fps.value())))
        self.play_btn.setText("⏸ Pausar")
        self._show_frame(self.frame_slider.value())

    def _play_tick(self) -> None:
        nxt = self.frame_slider.value() + 1
        self.frame_slider.setValue(0 if nxt > self.frame_slider.maximum() else nxt)

    def _pause(self) -> None:
        self.play_timer.stop()
        self.play_btn.setText("▶ Reproducir")
        self._schedule_thumbnail()

    def _stop_preview(self) -> None:
        """Termina la vista previa y devuelve el visor a la vista libre."""
        self._pause()
        if self.preview_active:
            self.preview_active = False
            if self.saved_camera is not None:
                cam = self.viewer.camera
                cam.position = self.saved_camera.position
                cam.focal_point = self.saved_camera.focal_point
                cam.up = self.saved_camera.view_up
                self.viewer.renderer.reset_camera_clipping_range()
            self.saved_camera = None
            self._apply_rest_matrices()
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(0)
        self.frame_slider.blockSignals(False)
        self._update_frame_label(0)
        self._schedule_thumbnail()

    def _schedule_thumbnail(self) -> None:
        # Durante la reproducción solo se anima el visor; la miniatura se
        # actualiza al pausar para no frenar la reproducción.
        if not self.play_timer.isActive():
            self.thumb_timer.start()

    def _update_thumbnail(self) -> None:
        if self.scene.is_empty:
            self.thumbnail.setPixmap(QPixmap())
            self.thumbnail.setText("Sin modelos visibles")
            return
        config = self._build_config()
        try:
            config.validate()
            img = render_single_frame(self.scene, config, self.frame_slider.value(), self._user_camera())
        except Exception as exc:  # noqa: BLE001
            self.thumbnail.setPixmap(QPixmap())
            self.thumbnail.setText(f"⚠ {exc}")
            return
        pix = _array_to_pixmap(img).scaled(
            THUMB_MAX_W, THUMB_MAX_H, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.thumbnail.setPixmap(pix)

    # ------------------------------------------------------------------ #
    # Cámara
    # ------------------------------------------------------------------ #
    def _update_camera_widgets(self) -> None:
        self.rotation_box.setVisible(self.cam_rotation.isChecked())
        self.trajectory_box.setVisible(self.cam_trajectory.isChecked())

    def _current_pose(self) -> CameraPose:
        cam = self.viewer.camera
        return CameraPose(tuple(cam.position), tuple(cam.focal_point), tuple(cam.up))

    def _add_keyframe(self) -> None:
        pose = self._current_pose()
        self.trajectory.append(pose)
        self._refresh_keyframe_list(len(self.trajectory) - 1)

    def _remove_keyframe(self) -> None:
        row = self.keyframe_list.currentRow()
        if row >= 0:
            del self.trajectory[row]
            self._refresh_keyframe_list(min(row, len(self.trajectory) - 1))

    def _move_keyframe(self, delta: int) -> None:
        row = self.keyframe_list.currentRow()
        new = row + delta
        if row < 0 or not 0 <= new < len(self.trajectory):
            return
        self.trajectory[row], self.trajectory[new] = self.trajectory[new], self.trajectory[row]
        self._refresh_keyframe_list(new)

    def _clear_keyframes(self) -> None:
        self.trajectory.clear()
        self._refresh_keyframe_list(-1)

    def _refresh_keyframe_list(self, select: int) -> None:
        self.keyframe_list.clear()
        for i, p in enumerate(self.trajectory, start=1):
            self.keyframe_list.addItem(f"Vista {i}: pos {_fmt_vec(p.position)}")
        if select >= 0:
            self.keyframe_list.setCurrentRow(select)
        self._on_settings_changed()

    def _go_to_keyframe(self) -> None:
        row = self.keyframe_list.currentRow()
        if row < 0:
            return
        pose = self.trajectory[row]
        cam = self.viewer.camera
        cam.position, cam.focal_point, cam.up = pose.position, pose.focal_point, pose.view_up
        self.viewer.renderer.reset_camera_clipping_range()
        self.viewer.render()

    # ------------------------------------------------------------------ #
    # Exportación
    # ------------------------------------------------------------------ #
    def _build_config(self) -> AnimationConfig:
        if self.cam_rotation.isChecked():
            mode = CameraMode.ROTATION
        elif self.cam_trajectory.isChecked():
            mode = CameraMode.TRAJECTORY
        else:
            mode = CameraMode.FIXED
        return AnimationConfig(
            fps=self.fps.value(),
            duration_s=self.duration.value(),
            width=self.width_box.value(),
            height=self.height_box.value(),
            background_color=self.bg_color.color,
            transparent_background=self.transparent_bg.isChecked(),
            model_color=self.model_color.color,
            show_edges=self.show_edges.isChecked(),
            loop_gif=self.loop_gif.isChecked(),
            camera_mode=mode,
            rotation=RotationSettings(
                axis=self.rot_axis.currentText(),
                turns=self.rot_turns.value(),
                clockwise=self.rot_direction.currentText() == "Horario",
                elevation_deg=self.rot_elevation.value(),
            ),
            trajectory=list(self.trajectory),
            transform=_settings_from_rows(self.transform_box.isChecked(), self.transform_rows),
        )

    def _export(self) -> None:
        if self.scene.is_empty:
            QMessageBox.warning(self, "Sin modelo", "Primero agrega un modelo (o muestra alguno oculto).")
            return
        config = self._build_config()
        try:
            config.validate()
        except ValueError as exc:
            QMessageBox.warning(self, "Configuración inválida", str(exc))
            return

        path, selected = QFileDialog.getSaveFileName(
            self, "Guardar animación", "animacion.gif",
            "GIF animado (*.gif);;Video MP4 (*.mp4);;Video WebM (*.webm)",
        )
        if not path:
            return
        out = Path(path)
        if out.suffix.lower() not in (".gif", ".mp4", ".webm"):
            ext = ".mp4" if "mp4" in selected.lower() else ".webm" if "webm" in selected.lower() else ".gif"
            out = out.with_suffix(ext)

        if out.suffix.lower() in (".mp4", ".webm") and (config.width % 2 or config.height % 2):
            config.width += config.width % 2
            config.height += config.height % 2
        try:
            check_output(config, out)
        except ValueError as exc:
            QMessageBox.warning(self, "Formato no compatible", str(exc))
            return
        self._pause()

        total = config.total_frames
        dlg = QProgressDialog(f"Renderizando {out.name}…", "Cancelar", 0, total, self)
        dlg.setWindowTitle("Exportando")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setValue(0)

        def progress(done: int, total_: int) -> bool:
            dlg.setValue(done)
            dlg.setLabelText(f"Renderizando {out.name}: fotograma {done} de {total_}")
            QApplication.processEvents()
            return not dlg.wasCanceled()

        try:
            export_animation(self.scene, config, out, self._user_camera(), progress)
        except ExportCancelled:
            dlg.close()
            QMessageBox.information(self, "Cancelado", "La exportación fue cancelada.")
            return
        except Exception as exc:  # noqa: BLE001
            dlg.close()
            self._error("Error al exportar", exc)
            return
        dlg.close()
        QMessageBox.information(self, "Listo", f"Animación guardada en:\n{out}")

    # ------------------------------------------------------------------ #
    def _error(self, title: str, exc: Exception) -> None:
        QMessageBox.critical(self, title, f"{type(exc).__name__}: {exc}")

    def closeEvent(self, event) -> None:  # noqa: N802
        self.play_timer.stop()
        self.thumb_timer.stop()
        self._detach_gizmo()
        self.viewer.close()
        super().closeEvent(event)


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
