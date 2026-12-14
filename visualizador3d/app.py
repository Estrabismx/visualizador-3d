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
from PySide6.QtCore import QEvent, QItemSelectionModel, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QImage, QKeySequence, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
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
    QHeaderView,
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
    STANDARD_VIEWS,
    AnimationConfig,
    CameraMode,
    CameraPose,
    RotationSettings,
    TransformSettings,
    bounds_center,
    closest_point_on_axis,
    is_standard_view,
    linear_time,
    standard_view_camera,
)
from .exporter import (
    ExportCancelled,
    SceneAnimator,
    check_output,
    export_animation,
    render_single_frame,
)
from .history import History
from .loader import file_dialog_filter, list_sequence, load_mesh, load_pieces
from .scene import (
    Placement,
    Scene,
    SceneNode,
    ViewKeyframe,
    frustum_touches,
    move_nodes,
    node_from_pieces,
    nodes_bounds,
    same_placement,
    side_offset,
)

EMPTY_MESSAGE = (
    "No hay modelos cargados\n\n"
    "Usa «Agregar archivo…» o «Abrir carpeta de fotogramas…»"
)
HIDDEN_MESSAGE = "Todos los objetos están ocultos\n\nMárcalos en la lista de la escena"
THUMB_MAX_W, THUMB_MAX_H = 400, 260
NODE_ID_ROLE = Qt.UserRole + 1
FREE_VIEW = "Libre"
# Los cambios seguidos de un mismo control (p. ej. mantener pulsada la flecha de
# un número) se juntan en un solo paso del historial.
HISTORY_DELAY_MS = 400


def _view_name(pose: CameraPose) -> str:
    return next((n for n in STANDARD_VIEWS if is_standard_view(pose, n)), FREE_VIEW)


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
        self.selected_ids: list[int] = []  # en el orden de la lista
        self.views: list[ViewKeyframe] = []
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
        self.history_timer = QTimer(self)
        self.history_timer.setSingleShot(True)
        self.history_timer.setInterval(HISTORY_DELAY_MS)
        self.history_timer.timeout.connect(self._commit_history)
        self._build_toolbar()

        splitter = QSplitter(Qt.Horizontal)
        self.viewer = QtInteractor(splitter)
        self.viewer.set_background("#ffffff")
        self.viewer.add_axes()
        splitter.addWidget(self.viewer.interactor)
        # Clic (sin arrastrar) sobre una pieza del visor: la selecciona.
        self._press_pos = None
        # Ctrl + arrastrar: esquina inicial del área de selección y su recuadro.
        self._area_start = None
        self._area_actor = None
        self.viewer.interactor.installEventFilter(self)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.addWidget(self._build_scene_group())
        layout.addWidget(self._build_object_group())
        layout.addWidget(self._build_appearance_group())
        layout.addWidget(self._build_camera_group())
        layout.addWidget(self._build_views_group())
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
        self._rebuild_viewer()
        self._refresh_tree()
        self.history = History(self._capture_state())
        self._update_history_actions()
        # Que Ctrl+Z dentro de un campo numérico deshaga el último cambio de la
        # escena y no solo el texto del campo.
        for box in panel.findChildren(QAbstractSpinBox):
            box.installEventFilter(self)

    # ------------------------------------------------------------------ #
    # Construcción del panel
    # ------------------------------------------------------------------ #
    def _build_toolbar(self) -> None:
        bar = self.addToolBar("Edición")
        bar.setMovable(False)
        bar.setContextMenuPolicy(Qt.PreventContextMenu)
        self.undo_action = QAction("↶ Deshacer", self)
        self.undo_action.setShortcut(QKeySequence("Ctrl+Z"))
        self.undo_action.setToolTip("Deshacer el último cambio (Ctrl+Z)")
        self.undo_action.triggered.connect(self._undo)
        self.redo_action = QAction("↷ Rehacer", self)
        self.redo_action.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.redo_action.setToolTip("Rehacer el cambio deshecho (Ctrl+Y)")
        self.redo_action.triggered.connect(self._redo)
        bar.addAction(self.undo_action)
        bar.addAction(self.redo_action)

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
        self.tree.setHeaderLabels(["Objetos (casilla = visible)", "Bloquear"])
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tree.setMinimumHeight(150)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.itemChanged.connect(self._on_tree_item_changed)
        self.tree.itemSelectionChanged.connect(self._on_tree_selection)
        lay.addWidget(self.tree)
        hint = QLabel("Haz clic en una pieza, en el visor o en la lista, para moverla por separado. "
                      "Selecciona el grupo en la lista para mover todo junto. "
                      "Con Shift + clic seleccionas varios, y con Ctrl + arrastrar en el visor, "
                      "todos los que toque el área. "
                      "Lo bloqueado se ve y se exporta, pero no se puede editar.")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        btns = QHBoxLayout()
        self.duplicate_btn = QPushButton("Duplicar")
        self.duplicate_btn.clicked.connect(self._duplicate_selected)
        self.lock_btn = QPushButton("Bloquear")
        self.lock_btn.setToolTip("Bloquea o desbloquea lo seleccionado en la lista")
        self.lock_btn.clicked.connect(self._toggle_lock_selected)
        self.delete_btn = QPushButton("Eliminar")
        self.delete_btn.clicked.connect(self._delete_selected)
        self.clear_btn = QPushButton("Vaciar escena")
        self.clear_btn.clicked.connect(self._clear_scene)
        for b in (self.duplicate_btn, self.lock_btn, self.delete_btn, self.clear_btn):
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
        self.pos_label = QLabel("Posición")
        grid.addWidget(self.pos_label, 1, 0)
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
        self.show_ground.toggled.connect(lambda *_: self._schedule_commit())
        form.addRow("Fondo:", self.bg_color)
        form.addRow(self.transparent_bg)
        form.addRow("Color por defecto:", self.model_color)
        form.addRow(self.show_edges)
        form.addRow(self.show_ground)
        return box

    def _build_camera_group(self) -> QGroupBox:
        box = QGroupBox("4. Cámara")
        lay = QVBoxLayout(box)

        view_row = QHBoxLayout()
        view_row.addWidget(QLabel("Vista:"))
        self.view_combo = QComboBox()
        self.view_combo.addItems([FREE_VIEW, *STANDARD_VIEWS])
        self.view_combo.setToolTip("Orienta la cámara del visor y encuadra la escena. "
                                   "Al rotar con el mouse vuelve a «Libre».")
        # «activated» también se emite al volver a elegir la misma vista, útil
        # para encuadrar de nuevo después de desplazarse.
        self.view_combo.activated.connect(lambda *_: self._apply_view(self.view_combo.currentText()))
        view_row.addWidget(self.view_combo, 1)
        lay.addLayout(view_row)
        mouse_hint = QLabel("En el visor: clic izquierdo + arrastrar = rotar; Shift + clic izquierdo + "
                            "arrastrar = desplazar; Ctrl + clic izquierdo + arrastrar = área de selección; "
                            "rueda = acercar o alejar.")
        mouse_hint.setWordWrap(True)
        lay.addWidget(mouse_hint)

        self.cam_fixed = QRadioButton("Fija (usa la vista actual del visor)")
        self.cam_rotation = QRadioButton("Rotación 360°")
        self.cam_trajectory = QRadioButton("Trayectoria (recorre las vistas de la sección 5)")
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

        return box

    def _build_views_group(self) -> QGroupBox:
        box = QGroupBox("5. Animación por vistas")
        tlay = QVBoxLayout(box)
        hint = QLabel(
            "Cada vista guarda la cámara y la posición, rotación y escala de las piezas. Coloca las "
            "piezas, pulsa «Agregar vista», muévelas y agrega otra: el video pasa de una a la "
            "siguiente. Para corregir una, ve a ella (doble clic), haz el cambio y pulsa «Actualizar»."
        )
        hint.setWordWrap(True)
        tlay.addWidget(hint)
        self.move_pieces = QCheckBox("Mover las piezas entre vistas")
        self.move_pieces.setChecked(True)
        tlay.addWidget(self.move_pieces)
        camera_hint = QLabel("Para que la cámara también cambie, elige «Trayectoria» en la sección 4.")
        camera_hint.setWordWrap(True)
        tlay.addWidget(camera_hint)
        self.keyframe_list = QListWidget()
        self.keyframe_list.setMaximumHeight(130)
        self.keyframe_list.itemDoubleClicked.connect(self._go_to_keyframe)
        tlay.addWidget(self.keyframe_list)
        btns = QGridLayout()
        for i, (text, slot) in enumerate([
            ("Agregar vista", self._add_keyframe),
            ("Actualizar", self._update_keyframe),
            ("Ir a la vista", self._go_to_keyframe),
            ("Subir", lambda: self._move_keyframe(-1)),
            ("Bajar", lambda: self._move_keyframe(1)),
            ("Eliminar", self._remove_keyframe),
            ("Limpiar", self._clear_keyframes),
        ]):
            b = QPushButton(text)
            b.clicked.connect(slot)
            btns.addWidget(b, i // 3, i % 3)
        tlay.addLayout(btns)
        return box

    def _build_transform_group(self) -> QGroupBox:
        box = QGroupBox("6. Transformación de toda la escena (inicial → final)")
        box.setCheckable(True)
        box.setChecked(False)
        self.transform_box = box
        self.transform_rows = _transform_grid(box)
        return box

    def _build_preview_group(self) -> QGroupBox:
        box = QGroupBox("7. Vista previa")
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
        box = QGroupBox("8. Exportación")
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
        self.loop_gif.toggled.connect(lambda *_: self._schedule_commit())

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
                  self.transparent_bg, self.move_pieces):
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
        self._scene_changed(select=[node.id], reset_camera=True)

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
        self._scene_changed(select=[node.id], reset_camera=True)

    def _clear_scene(self) -> None:
        if not self.scene.roots:
            return
        removable = self.scene.editable([r.id for r in self.scene.roots])
        if not removable:
            QMessageBox.information(self, "Vaciar escena", "Todos los objetos están bloqueados.")
            return
        question = "¿Quitar todos los objetos de la escena?"
        if any(n.locked for n in self.scene.walk()):
            question += " Los bloqueados se conservan."
        if QMessageBox.question(self, "Vaciar escena", question) != QMessageBox.Yes:
            return
        self._stop_preview()
        for node in removable:
            self.scene.remove(node)
        if not self.scene.roots:
            self._clear_keyframes()
        self._scene_changed()

    def _selected_nodes(self) -> list[SceneNode]:
        """Lo seleccionado que se puede editar: sin lo bloqueado ni las piezas
        cuyo grupo también está seleccionado."""
        return self.scene.editable(self.selected_ids)

    def _selected_node(self) -> SceneNode | None:
        """El nodo seleccionado, solo si es uno."""
        nodes = self._selected_nodes()
        return nodes[0] if len(nodes) == 1 else None

    def _duplicate_selected(self) -> None:
        nodes = [n for n in self._selected_nodes() if not n.is_sequence]
        if not nodes:
            return
        self._stop_preview()
        # Todas las copias se desplazan lo mismo, para conservar el conjunto.
        offset = side_offset(nodes)
        clones = [self.scene.duplicate(n, offset) for n in nodes]
        self._scene_changed(select=[c.id for c in clones])

    def _delete_selected(self) -> None:
        nodes = self._selected_nodes()
        if not nodes:
            return
        self._stop_preview()
        parent = nodes[0].parent if len(nodes) == 1 else None
        for node in nodes:
            self.scene.remove(node)
        still_there = parent is not None and self.scene.find(parent.id) is not None
        self._scene_changed(select=[parent.id] if still_there else [])

    def _scene_changed(self, select: list[int] | None = None, reset_camera: bool = False) -> None:
        """Tras cambiar la estructura de la escena: redibuja todo."""
        self.selected_ids = list(select or [])
        self._rebuild_viewer()
        self._refresh_tree()
        if reset_camera and not self.scene.is_empty:
            self.viewer.reset_camera(bounds=self.scene.bounds(animated=False))
            self.viewer.render()
        self._commit_history()

    # ------------------------------------------------------------------ #
    # Deshacer / rehacer
    # ------------------------------------------------------------------ #
    def _setting_widgets(self) -> list[QWidget]:
        """Controles de configuración que forman parte del historial."""
        widgets = [
            self.bg_color, self.model_color, self.show_edges, self.transparent_bg, self.show_ground,
            self.cam_fixed, self.cam_rotation, self.cam_trajectory,
            self.rot_axis, self.rot_turns, self.rot_direction, self.rot_elevation, self.move_pieces,
            self.transform_box, self.fps, self.duration, self.width_box, self.height_box, self.loop_gif,
        ]
        return widgets + [b for row in self.transform_rows for b in row.boxes]

    def _capture_state(self) -> tuple:
        values = []
        for w in self._setting_widgets():
            if isinstance(w, ColorButton):
                values.append(w.color)
            elif isinstance(w, QComboBox):
                values.append(w.currentIndex())
            elif isinstance(w, QAbstractSpinBox):
                values.append(w.value())
            else:
                values.append(w.isChecked())
        return self.scene.snapshot(), tuple(self.views), tuple(values)

    def _restore_state(self, state: tuple) -> None:
        self._stop_preview()
        scene, views, values = state
        self.scene = Scene.from_snapshot(scene)
        self.views = list(views)
        for w, value in zip(self._setting_widgets(), values):
            w.blockSignals(True)
            if isinstance(w, ColorButton):
                w.set_color(value)
            elif isinstance(w, QComboBox):
                w.setCurrentIndex(value)
            elif isinstance(w, QAbstractSpinBox):
                w.setValue(value)
            elif value or not isinstance(w, QRadioButton):
                w.setChecked(value)  # los demás botones de radio se apagan solos
            w.blockSignals(False)
        self.bg_color.setEnabled(not self.transparent_bg.isChecked())
        self._update_camera_widgets()
        row = self.keyframe_list.currentRow()
        self._refresh_keyframe_list(min(row, len(self.views) - 1))
        # Se conserva la selección de lo que sigue existiendo.
        self.selected_ids = [i for i in self.selected_ids if self.scene.find(i) is not None]
        self._rebuild_viewer()
        self._refresh_tree()
        self.history_timer.stop()
        self._update_history_actions()

    def _schedule_commit(self) -> None:
        self.history_timer.start()

    def _commit_history(self) -> None:
        self.history_timer.stop()
        self.history.commit(self._capture_state())
        self._update_history_actions()

    def _update_history_actions(self) -> None:
        self.undo_action.setEnabled(self.history.can_undo)
        self.redo_action.setEnabled(self.history.can_redo)

    def _flush_edits(self) -> bool:
        """Guarda los cambios aún sin registrar. False si no se puede cambiar el
        historial ahora (a mitad de un arrastre)."""
        if self.gizmo is not None and self.gizmo._pressing_down:
            return False
        focused = QApplication.focusWidget()
        if isinstance(focused, QAbstractSpinBox):
            focused.interpretText()  # número escrito sin pulsar Enter
        self._commit_history()
        return True

    def _undo(self) -> None:
        if self._flush_edits():
            state = self.history.undo()
            if state is not None:
                self._restore_state(state)

    def _redo(self) -> None:
        if self._flush_edits():
            state = self.history.redo()
            if state is not None:
                self._restore_state(state)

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
            if node.id in self.selected_ids:
                item.setSelected(True)
                self.tree.setCurrentItem(item, 0, QItemSelectionModel.NoUpdate)

        for root in self.scene.roots:
            add(root, None)
        self.tree.blockSignals(False)
        self._update_lock_marks()
        self._update_object_editor()
        self._update_scene_info()

    def _update_lock_marks(self) -> None:
        """Marca la casilla de lo bloqueado y atenúa su nombre (y el de las
        piezas de un grupo bloqueado)."""
        self.tree.blockSignals(True)
        for item in self.tree.findItems("*", Qt.MatchWildcard | Qt.MatchRecursive):
            node = self.scene.find(item.data(0, NODE_ID_ROLE))
            item.setCheckState(1, Qt.Checked if node.locked else Qt.Unchecked)
            group = QPalette.Disabled if node.effective_locked() else QPalette.Active
            item.setForeground(0, self.tree.palette().brush(group, QPalette.Text))
        self.tree.blockSignals(False)

    def _locks_changed(self) -> None:
        self._update_lock_marks()
        self._update_object_editor()
        self._attach_gizmo()
        self._commit_history()

    def _toggle_lock_selected(self) -> None:
        nodes = self.scene.topmost(self.selected_ids)
        lock = not all(n.locked for n in nodes)
        for node in nodes:
            node.locked = lock
        self._locks_changed()

    def _on_tree_item_changed(self, item: QTreeWidgetItem, col: int) -> None:
        node = self.scene.find(item.data(0, NODE_ID_ROLE))
        if node is None:
            return
        if col == 1:
            node.locked = item.checkState(1) == Qt.Checked
            self._locks_changed()
            return
        node.visible = item.checkState(0) == Qt.Checked
        self._rebuild_viewer()
        self._update_scene_info()
        self._commit_history()

    def _on_tree_selection(self) -> None:
        self.selected_ids = [i.data(0, NODE_ID_ROLE) for i in self.tree.selectedItems()]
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
        nodes = self._selected_nodes()
        self.object_box.setEnabled(bool(nodes))
        self.duplicate_btn.setEnabled(any(not n.is_sequence for n in nodes))
        self.delete_btn.setEnabled(bool(nodes))
        chosen = self.scene.topmost(self.selected_ids)
        self.lock_btn.setEnabled(bool(chosen))
        self.lock_btn.setText(
            "Desbloquear" if chosen and all(n.locked for n in chosen) else "Bloquear")
        # Con varios elementos solo tiene sentido un valor común para la
        # posición (el centro del conjunto) y el color.
        single = len(nodes) == 1
        self.pos_label.setText("Posición" if single or not nodes else "Centro")
        for box in self.rot_row.boxes + self.scale_row.boxes:
            box.setEnabled(single)
        self.node_anim_box.setEnabled(single)
        if not nodes:
            if not chosen:
                text = "Selecciona un objeto o una pieza en la lista."
            elif any(n.locked for n in chosen):
                text = "Bloqueado: pulsa «Desbloquear» para editarlo."
            else:
                text = "Bloqueado: desbloquea su grupo, o sus piezas, para editarlo."
            self.object_name.setText(text)
            return
        self.node_color.set_color(nodes[0].effective_color(self.model_color.color))
        self.inherit_color_btn.setEnabled(any(n.color is not None for n in nodes))
        if not single:
            self.object_name.setText(
                f"<b>{len(nodes)} elementos seleccionados</b> — se mueven y rotan juntos. "
                "Para editar escala o animación, selecciona uno solo.")
            self.pos_row.set_value(bounds_center(nodes_bounds(nodes)))
            self._shown_center = np.array(self.pos_row.value())
            self.rot_row.set_value((0.0, 0.0, 0.0))
            self.scale_row.set_value((1.0, 1.0, 1.0))
            self.node_anim_box.blockSignals(True)
            self.node_anim_box.setChecked(False)
            self.node_anim_box.blockSignals(False)
            _rows_from_settings(TransformSettings(), self.node_anim_rows)
            return
        node = nodes[0]
        kind = "Grupo de piezas" if node.is_group else (
            "Secuencia de fotogramas" if node.is_sequence else "Pieza" if node.parent else "Objeto")
        self.object_name.setText(f"<b>{node.name}</b> — {kind}")
        p = node.placement
        self.pos_row.set_value(p.translation)
        self.rot_row.set_value(p.rotation_deg)
        self.scale_row.set_value(p.scale)
        self.node_anim_box.blockSignals(True)
        self.node_anim_box.setChecked(node.animation.enabled)
        self.node_anim_box.blockSignals(False)
        _rows_from_settings(node.animation, self.node_anim_rows)

    def _on_placement_edited(self, *_) -> None:
        nodes = self._selected_nodes()
        if not nodes:
            return
        if len(nodes) == 1:
            nodes[0].placement = Placement(
                self.pos_row.value(), self.rot_row.value(), self.scale_row.value())
        else:
            # Respecto de lo mostrado (redondeado), para no mover los otros ejes.
            center = np.array(self.pos_row.value())
            delta = np.eye(4)
            delta[:3, 3] = center - self._shown_center
            self._shown_center = center
            move_nodes(nodes, delta)
        self._placement_changed()

    def _on_node_anim_edited(self, *_) -> None:
        node = self._selected_node()
        if node is None:
            return
        node.animation = _settings_from_rows(self.node_anim_box.isChecked(), self.node_anim_rows)
        self._on_settings_changed()

    def _on_node_color_picked(self) -> None:
        self._set_selected_color(self.node_color.color)

    def _on_node_color_reset(self) -> None:
        self._set_selected_color(None)

    def _set_selected_color(self, color: str | None) -> None:
        nodes = self._selected_nodes()
        if nodes:
            for node in nodes:
                node.color = color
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
        self._schedule_commit()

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
        if obj is not self.viewer.interactor:  # un campo numérico
            if event.type() == QEvent.ShortcutOverride and any(
                    event.keyCombination() == key[0]
                    for action in (self.undo_action, self.redo_action) for key in action.shortcuts()):
                event.ignore()  # que lo reciba la ventana y no el texto del campo
                return True
            return super().eventFilter(obj, event)
        if self._area_event(event):
            return True  # VTK no lo recibe: con Ctrl giraría la cámara
        if event.type() in (QEvent.MouseButtonRelease, QEvent.Wheel):
            QTimer.singleShot(0, self._on_view_moved)
        if (event.type() in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick)
                and event.button() == Qt.LeftButton):
            self._press_pos = event.position()
            self._shift_click = bool(event.modifiers() & Qt.ShiftModifier)
            if self._shift_click:
                # Shift + clic agrega o quita de la selección y Shift + arrastrar
                # desplaza la vista, aunque empiecen sobre una flecha o un anillo.
                self._release_gizmo_handle()
            # Sobre una flecha o anillo, hasta un arrastre corto es mover la pieza.
            on_gizmo = self.gizmo is not None and self.gizmo._selected_actor is not None
            self._click_slack = 1 if on_gizmo else QApplication.startDragDistance()
        elif (event.type() == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton
              and self._press_pos is not None):
            moved = (event.position() - self._press_pos).manhattanLength()
            pos, self._press_pos = event.position(), None
            toggle = self._shift_click
            if moved <= self._click_slack:
                # Después de que VTK termine de procesar el clic.
                QTimer.singleShot(0, lambda: self._select_at(pos.x(), pos.y(), toggle))
        return super().eventFilter(obj, event)

    # ------------------------------------------------------------------ #
    # Área de selección (Ctrl + arrastrar)
    # ------------------------------------------------------------------ #
    def _area_event(self, event) -> bool:
        """Procesa el evento si es parte de un área de selección."""
        kind = event.type()
        if kind in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick):
            mods = event.modifiers()
            if (event.button() == Qt.LeftButton and mods & Qt.ControlModifier
                    and not mods & Qt.ShiftModifier):
                self._area_start = event.position()
                self._press_pos = None
        if self._area_start is None:
            return False
        if kind == QEvent.MouseMove:
            start, pos = self._area_start, event.position()
            dragged = (pos - start).manhattanLength() > QApplication.startDragDistance()
            if not self.preview_active and (self._area_actor is not None or dragged):
                self._draw_area(self._display_rect(start, pos))
        elif kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
            start, self._area_start = self._area_start, None
            if self._area_actor is not None:
                self.viewer.renderer.RemoveViewProp(self._area_actor)
                self._area_actor = None
                self._select_area(self._display_rect(start, event.position()))
        return kind in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick,
                        QEvent.MouseMove, QEvent.MouseButtonRelease)

    def _display_rect(self, a, b) -> tuple[float, float, float, float]:
        """Rectángulo (x0, y0, x1, y1) en píxeles de VTK entre dos puntos de Qt."""
        widget = self.viewer.interactor
        ratio = widget.devicePixelRatioF()
        xs = sorted(p.x() * ratio for p in (a, b))
        ys = sorted((widget.height() - 1 - p.y()) * ratio for p in (a, b))
        # Un arrastre recto no encierra nada: al menos un píxel de ancho y alto.
        return xs[0], ys[0], max(xs[1], xs[0] + 1), max(ys[1], ys[0] + 1)

    def _draw_area(self, rect: tuple[float, float, float, float]) -> None:
        # Se dibuja con VTK porque Qt no puede pintar encima del visor.
        if self._area_actor is None:
            self._area_actor = vtk.vtkActor2D()
            self._area_actor.SetMapper(vtk.vtkPolyDataMapper2D())
            prop = self._area_actor.GetProperty()
            prop.SetColor(pv.Color("#f0ad4e").float_rgb)
            prop.SetLineWidth(2)
            self.viewer.renderer.AddViewProp(self._area_actor)
        x0, y0, x1, y1 = rect
        corners = np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]], float)
        self._area_actor.GetMapper().SetInputData(pv.PolyData(corners, lines=[5, 0, 1, 2, 3, 0]))
        self.viewer.render()

    def _select_area(self, rect: tuple[float, float, float, float]) -> None:
        """Selecciona las piezas visibles y sin bloquear que toca el área, también
        las tapadas por otras. Si no toca ninguna, quita la selección."""
        x0, y0, x1, y1 = rect
        ren = self.viewer.renderer
        corners = []  # las 8 esquinas en la escena, en el orden que pide VTK
        for x, y in ((x0, y0), (x0, y1), (x1, y0), (x1, y1)):
            for depth in (0.0, 1.0):
                ren.SetDisplayPoint(x, y, depth)
                ren.DisplayToWorld()
                p = np.array(ren.GetWorldPoint())
                corners.append(p / p[3])
        corners = np.array(corners)
        ids = {
            leaf.id for leaf in self.scene.visible_leaves()
            if not leaf.effective_locked()
            and frustum_touches(leaf.frames[0], leaf.world_matrix(animated=False), corners)
        }
        self.tree.blockSignals(True)
        self.tree.clearSelection()
        for item in self.tree.findItems("*", Qt.MatchWildcard | Qt.MatchRecursive):
            if item.data(0, NODE_ID_ROLE) in ids:
                item.setSelected(True)
                self.tree.setCurrentItem(item, 0, QItemSelectionModel.NoUpdate)
        self.tree.blockSignals(False)
        self.tree.viewport().update()
        self._on_tree_selection()

    def _select_at(self, x: float, y: float, toggle: bool = False) -> None:
        """Selecciona la pieza visible en ese punto (con ``toggle``, la agrega o
        la quita de la selección); en el vacío no hace nada."""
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
                if self.scene.find(leaf_id).effective_locked():
                    return
                self._select_node(leaf_id, toggle)
                return

    def _select_node(self, node_id: int, toggle: bool = False) -> None:
        pending = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        while pending:
            item = pending.pop()
            if item.data(0, NODE_ID_ROLE) == node_id:
                mode = QItemSelectionModel.Toggle if toggle else QItemSelectionModel.ClearAndSelect
                self.tree.setCurrentItem(item, 0, mode)  # actualiza el editor y las flechas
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

    def _release_gizmo_handle(self) -> None:
        """Suelta la flecha o anillo bajo el cursor, para que no capte el clic."""
        gizmo = self.gizmo
        if gizmo is None or gizmo._selected_actor is None:
            return
        for handles in (gizmo._arrows, gizmo._circles):
            if gizmo._selected_actor in handles:
                index = handles.index(gizmo._selected_actor)
                gizmo._selected_actor.prop.color = gizmo._axes_colors[index]
        gizmo._selected_actor = None

    def _attach_gizmo(self) -> None:
        """Muestra un recuadro en cada elemento seleccionado y un único control de
        mover/rotar para todos (no durante la vista previa)."""
        self._detach_gizmo()
        selected = self._selected_nodes()
        nodes = [n for n in selected if any(leaf.id in self.actors for leaf in n.leaves())]
        if not nodes or self.preview_active:
            self.viewer.render()
            return
        leaves = [leaf for n in nodes for leaf in n.leaves() if leaf.id in self.actors]
        bounds = nodes_bounds(nodes)
        boxes = [pv.Box(bounds=n.world_bounds(animated=False)).outline() for n in nodes]
        outline = self.viewer.add_mesh(
            pv.merge(boxes) if len(boxes) > 1 else boxes[0], color="#f0ad4e", line_width=2,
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
            # Entre varios elementos separados no hace falta que sobresalgan: con
            # el tamaño del conjunto se saldrían de la vista.
            scale = max(0.6 if len(nodes) == 1 else 0.3, 0.15 * scene_size / max(diagonal(bounds), 1e-9))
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
        """Al soltar: guarda el movimiento en la colocación de lo seleccionado."""
        nodes = self._selected_nodes()
        delta = self._gizmo_delta()
        if not nodes or delta is None or np.allclose(delta, np.eye(4)):
            return
        move_nodes(nodes, delta)
        self._update_object_editor()
        self._placement_changed()
        self._commit_history()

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
        self._schedule_commit()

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
                self._set_pose(self.saved_camera)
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

    def _current_pose(self) -> CameraPose:
        cam = self.viewer.camera
        return CameraPose(tuple(cam.position), tuple(cam.focal_point), tuple(cam.up))

    def _set_pose(self, pose: CameraPose) -> None:
        cam = self.viewer.camera
        cam.position, cam.focal_point, cam.up = pose.position, pose.focal_point, pose.view_up
        self.viewer.renderer.reset_camera_clipping_range()

    def _apply_view(self, name: str) -> None:
        """Orienta la cámara en una vista estándar y encuadra la escena. «Libre»
        deja la cámara donde está."""
        if name == FREE_VIEW:
            return
        self._stop_preview()
        cam = self.viewer.camera
        self._set_pose(standard_view_camera(name, cam.focal_point, cam.distance))
        bounds = self.scene.bounds(animated=False)
        if bounds is not None:
            self.viewer.reset_camera(bounds=bounds)
        self.viewer.render()
        self._schedule_thumbnail()

    def _on_view_moved(self) -> None:
        """Tras mover la cámara: el selector muestra la vista estándar en la que
        quedó o, si no es ninguna, «Libre»."""
        if self.preview_active:
            return
        self.view_combo.setCurrentText(_view_name(self._current_pose()))
        self._schedule_thumbnail()

    def _add_keyframe(self) -> None:
        self.views.append(self._capture_view())
        self._refresh_keyframe_list(len(self.views) - 1)

    def _capture_view(self) -> ViewKeyframe:
        """La cámara y las piezas tal como se ven ahora en el visor (también a
        mitad de la vista previa)."""
        placements = self.scene.placements()
        animator = self._animator() if self.preview_active else None
        if animator is not None:
            t = linear_time(self.frame_slider.value(), animator.total)
            placements.update(animator.placements(t))
        return ViewKeyframe(self._current_pose(), placements)

    def _update_keyframe(self) -> None:
        row = self.keyframe_list.currentRow()
        if row >= 0:
            self.views[row] = self._capture_view()
            self._refresh_keyframe_list(row)

    def _remove_keyframe(self) -> None:
        row = self.keyframe_list.currentRow()
        if row >= 0:
            del self.views[row]
            self._refresh_keyframe_list(min(row, len(self.views) - 1))

    def _move_keyframe(self, delta: int) -> None:
        row = self.keyframe_list.currentRow()
        new = row + delta
        if row < 0 or not 0 <= new < len(self.views):
            return
        self.views[row], self.views[new] = self.views[new], self.views[row]
        self._refresh_keyframe_list(new)

    def _clear_keyframes(self) -> None:
        self.views.clear()
        self._refresh_keyframe_list(-1)

    def _refresh_keyframe_list(self, select: int) -> None:
        self.keyframe_list.clear()
        for i, view in enumerate(self.views):
            text = f"Vista {i + 1}: cámara {_view_name(view.pose).lower()}"
            if i > 0:
                before = self.views[i - 1].placements
                moved = sum(node_id in before and not same_placement(before[node_id], p)
                            for node_id, p in view.placements.items())
                text += f" · {moved} elemento(s) cambian" if moved else " · piezas sin cambios"
            self.keyframe_list.addItem(text)
        if select >= 0:
            self.keyframe_list.setCurrentRow(select)
        self._on_settings_changed()

    def _go_to_keyframe(self) -> None:
        row = self.keyframe_list.currentRow()
        if row < 0:
            return
        view = self.views[row]
        self._stop_preview()
        self._set_pose(view.pose)
        self.scene.set_placements(view.placements)
        self._update_object_editor()
        self._placement_changed()
        self._on_view_moved()
        self._commit_history()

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
            trajectory=[v.pose for v in self.views],
            piece_views=[v.placements for v in self.views] if self.move_pieces.isChecked() else [],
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
        self.history_timer.stop()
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
