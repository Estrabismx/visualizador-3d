# Graph Report - visualizador-3d  (2026-12-11)

## Corpus Check
- Corpus is ~4,436 words - fits in a single context window. You may not need a graph.

## Summary
- 185 nodes · 421 edges · 13 communities (9 shown, 4 thin omitted)
- Extraction: 90% EXTRACTED · 10% INFERRED · 0% AMBIGUOUS · INFERRED: 44 edges (avg confidence: 0.89)
- Token cost: 46,243 input · 0 output

## Community Hubs (Navigation)
- Cámara y transformaciones
- Exportación y pruebas de I/O
- Ventana principal (GUI)
- Tiempo y render de fotogramas
- Widgets Qt y arranque
- Carga de modelos
- Documentación y dependencias
- Modos de animación (README)
- Formatos y secuencias (README)
- Suite de pruebas
- Dependencia numpy
- Dependencia Pillow

## God Nodes (most connected - your core abstractions)
1. `MainWindow` - 31 edges
2. `render_frames()` - 22 edges
3. `export_animation()` - 19 edges
4. `AnimationConfig` - 17 edges
5. `CameraPose` - 16 edges
6. `CameraMode` - 14 edges
7. `rotation_camera()` - 13 edges
8. `load_mesh()` - 13 edges
9. `transform_matrix()` - 12 edges
10. `trajectory_camera()` - 9 edges

## Surprising Connections (you probably didn't know these)
- `test_total_frames_and_validation()` --uses--> `CameraMode`  [INFERRED]
  tests/test_animation.py → visualizador3d/animation.py
- `test_sequence_index_stretches_over_duration()` --calls--> `sequence_index()`  [EXTRACTED]
  tests/test_animation.py → visualizador3d/animation.py
- `test_rotation_orbits_center_at_constant_distance()` --uses--> `RotationSettings`  [INFERRED]
  tests/test_animation.py → visualizador3d/animation.py
- `test_load_pyvista_formats()` --calls--> `load_mesh()`  [EXTRACTED]
  tests/test_io.py → visualizador3d/loader.py
- `test_load_trimesh_formats()` --calls--> `load_mesh()`  [EXTRACTED]
  tests/test_io.py → visualizador3d/loader.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Camera animation modes** — readme_camera_fixed_mode, readme_camera_rotation_360_mode, readme_camera_trajectory_mode [EXTRACTED 1.00]
- **Composable animation sources in one video** — readme_combinable_modes, readme_frame_sequence_folder, readme_object_transformation, readme_camera_trajectory_mode [EXTRACTED 1.00]
- **Video/GIF export stack** — requirements_imageio, requirements_imageio_ffmpeg, requirements_pillow, readme_exporter_module [INFERRED 0.75]

## Communities (13 total, 4 thin omitted)

### Community 0 - "Cámara y transformaciones"
Cohesion: 0.13
Nodes (20): test_rotation_direction(), test_rotation_orbits_center_at_constant_distance(), test_trajectory_hits_keyframes_and_keeps_distance(), test_transform_bounds(), test_transform_matrix_interpolates_about_center(), camera_distance(), CameraPose, interpolate_pose() (+12 more)

### Community 1 - "Exportación y pruebas de I/O"
Cohesion: 0.13
Nodes (18): test_total_frames_and_validation(), _cfg(), test_cancel_removes_partial_file(), test_export_gif_loop_flag(), test_export_mp4_with_everything_combined(), test_fixed_camera_and_rotation_render_differently(), test_list_sequence_natural_order(), test_load_errors() (+10 more)

### Community 2 - "Ventana principal (GUI)"
Cohesion: 0.12
Nodes (3): _fmt_vec(), MainWindow, file_dialog_filter()

### Community 3 - "Tiempo y render de fotogramas"
Cohesion: 0.15
Nodes (10): test_sequence_index_stretches_over_duration(), test_times(), bounds_center(), linear_time(), loop_time(), sequence_index(), union_bounds(), _apply_camera() (+2 more)

### Community 4 - "Widgets Qt y arranque"
Cohesion: 0.11
Nodes (3): ColorButton, main(), Vec3Row

### Community 5 - "Carga de modelos"
Cohesion: 0.23
Nodes (4): list_sequence(), load_mesh(), _load_with_trimesh(), _natural_key()

### Community 6 - "Documentación y dependencias"
Cohesion: 0.17
Nodes (13): app.py (graphical interface), Appearance settings (background, model color, mesh edges), Export (FPS, duration, resolution, GIF loop, cancellable progress bar), exporter.py (offscreen render, GIF/MP4 writing), GIF / MP4 output formats, PySide6 (GUI framework), PyVista (3D rendering), visualizador-3d (desktop app for 3D GIF/MP4 animations) (+5 more)

### Community 7 - "Modos de animación (README)"
Cohesion: 0.33
Nodes (4): animation.py (pure animation logic: cameras, interpolation, matrices), Camera mode: Fija (fixed current view), Camera mode: Rotacion 360 (axis, turns, direction, elevation), Object transformation (scale, translation, rotation interpolated start to end)

### Community 8 - "Formatos y secuencias (README)"
Cohesion: 0.50
Nodes (3): loader.py (model and sequence reading), Supported model formats (.stl .obj .ply .vtk .vtp .glb .gltf .off), trimesh>=5.2

## Knowledge Gaps
- **13 isolated node(s):** `Supported model formats (.stl .obj .ply .vtk .vtp .glb .gltf .off)`, `Appearance settings (background, model color, mesh edges)`, `Camera mode: Fija (fixed current view)`, `Camera mode: Rotacion 360 (axis, turns, direction, elevation)`, `Object transformation (scale, translation, rotation interpolated start to end)` (+8 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 67 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `MainWindow` connect `Ventana principal (GUI)` to `Cámara y transformaciones`, `Exportación y pruebas de I/O`, `Widgets Qt y arranque`?**
  _High betweenness centrality (0.181) - this node is a cross-community bridge._
- **Are the 6 inferred relationships involving `MainWindow` (e.g. with `AnimationConfig` and `CameraMode`) actually correct?**
  _`MainWindow` has 6 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Supported model formats (.stl .obj .ply .vtk .vtp .glb .gltf .off)`, `Appearance settings (background, model color, mesh edges)`, `Camera mode: Fija (fixed current view)` to the rest of the system?**
  _13 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Cámara y transformaciones` be split into smaller, more focused modules?**
  _Cohesion score 0.13086770981507823 - nodes in this community are weakly interconnected._
- **Why does `CameraPose` connect `Cámara y transformaciones` to `Exportación y pruebas de I/O`, `Ventana principal (GUI)`, `Tiempo y render de fotogramas`, `Widgets Qt y arranque`?**
  _High betweenness centrality (0.053) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `render_frames()` (e.g. with `AnimationConfig` and `.total_frames()`) actually correct?**
  _`render_frames()` has 5 INFERRED edges - model-reasoned connections that need verification._
- **Should `Exportación y pruebas de I/O` be split into smaller, more focused modules?**
  _Cohesion score 0.13446969696969696 - nodes in this community are weakly interconnected._