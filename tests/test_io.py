from pathlib import Path

import numpy as np
import pytest
import pyvista as pv
from PIL import Image

from visualizador3d.animation import AnimationConfig, CameraMode, CameraPose
from visualizador3d.exporter import ExportCancelled, export_animation
from visualizador3d.loader import _split_solids, list_sequence, load_mesh, load_pieces

STEP_FILE = Path(__file__).parent / "data" / "ensamblaje.step"


@pytest.mark.parametrize("ext", [".stl", ".obj", ".ply", ".vtp"])
def test_load_pyvista_formats(tmp_path, ext):
    p = tmp_path / f"m{ext}"
    if ext == ".obj":
        import trimesh
        trimesh.creation.box().export(p)
    else:
        pv.Sphere().save(p)
    m = load_mesh(p)
    assert m.n_points > 0 and m.n_cells > 0


@pytest.mark.parametrize("ext", [".glb", ".off"])
def test_load_trimesh_formats(tmp_path, ext):
    import trimesh
    p = tmp_path / f"m{ext}"
    trimesh.creation.icosphere().export(p)
    m = load_mesh(p)
    assert m.n_points > 0 and m.n_cells > 0


@pytest.mark.parametrize("name", ["pieza ñ.step", "PIEZA.STP"])
def test_load_step_in_millimetres(tmp_path, name):
    p = tmp_path / name
    p.write_bytes(STEP_FILE.read_bytes())
    m = load_mesh(p)
    assert m.n_cells > 0
    x0, x1, y0, y1, z0, z1 = m.bounds
    assert np.allclose([x1 - x0, y1 - y0, z1 - z0], [60, 215, 140], atol=0.1)
    assert list_sequence(tmp_path) == [p]


def test_step_pieces_keep_names_and_placement():
    pieces = dict(load_pieces(STEP_FILE))
    assert len(pieces) == 4
    assert {"Base", "Tuerca", "Perno ñ"} <= set(pieces)
    assert not any(n.isdigit() for n in pieces)
    assert np.allclose(pieces["Base"].bounds, [-5, 5, -10, 10, -15, 15], atol=1e-3)
    assert np.allclose(pieces["Tuerca"].center, [0, 200, 50], atol=1e-3)


def _joined(*parts):
    """Una sola malla con las piezas una tras otra, como la entrega el conversor."""
    return pv.merge([p.triangulate() for p in parts], merge_points=False)


def test_split_solids_in_contact():
    solids = _split_solids(_joined(pv.Cube(), pv.Cube(center=(1, 0, 0)), pv.Cube(center=(0, 1, 0))))
    assert [tuple(np.round(s.center, 3)) for s in solids] == [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    assert all(np.isclose(s.volume, 1) for s in solids)


def test_split_solids_keeps_cavity_with_its_solid():
    cavity = pv.Cube(x_length=0.5, y_length=0.5, z_length=0.5).triangulate()
    cavity = pv.PolyData(cavity.points, np.insert(cavity.faces.reshape(-1, 4)[:, :0:-1], 0, 3, axis=1).ravel())
    solids = _split_solids(_joined(pv.Cube(), cavity, pv.Cube(center=(5, 0, 0))))
    assert [s.n_cells for s in solids] == [24, 12]


def test_split_solids_leaves_open_surfaces_together():
    plane = pv.Plane(i_resolution=1, j_resolution=1)
    assert len(_split_solids(_joined(plane, plane.translate((0, 0, 5))))) == 1


def test_nested_pieces_become_subgroup():
    from visualizador3d.scene import node_from_pieces
    node = node_from_pieces("a", [("b", pv.Cube()), ("c", [("d", pv.Cube()), ("e", pv.Cube())])])
    assert [c.is_group for c in node.children] == [False, True] and len(node.leaves()) == 3


def test_invalid_step(tmp_path):
    bad = tmp_path / "malo.step"
    bad.write_text("basura")
    with pytest.raises(ValueError, match="STEP"):
        load_pieces(bad)


def test_load_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_mesh(tmp_path / "nada.stl")
    bad = tmp_path / "x.xyz"
    bad.write_text("1")
    with pytest.raises(ValueError):
        load_mesh(bad)


def test_list_sequence_natural_order(tmp_path):
    for n in (10, 2, 1):
        pv.Cube().save(tmp_path / f"frame_{n}.stl")
    (tmp_path / "notas.txt").write_text("x")
    assert [p.name for p in list_sequence(tmp_path)] == ["frame_1.stl", "frame_2.stl", "frame_10.stl"]


def _cfg(**kw):
    return AnimationConfig(fps=5, duration_s=1, width=64, height=48, **kw)


def test_export_gif_loop_flag(tmp_path):
    rot = CameraMode.ROTATION
    out = export_animation([pv.Cube()], _cfg(loop_gif=True, camera_mode=rot), tmp_path / "a.gif")
    im = Image.open(out)
    assert im.n_frames == 5 and im.size == (64, 48) and im.info["loop"] == 0
    out = export_animation([pv.Cube()], _cfg(loop_gif=False, camera_mode=rot), tmp_path / "b.gif")
    assert "loop" not in Image.open(out).info


def test_export_mp4_with_everything_combined(tmp_path):
    import imageio.v3 as iio
    c = _cfg(camera_mode=CameraMode.TRAJECTORY, trajectory=[
        CameraPose((5, 0, 0), (0, 0, 0), (0, 0, 1)),
        CameraPose((0, 5, 0), (0, 0, 0), (0, 0, 1)),
    ])
    c.transform.enabled = True
    c.transform.scale_end = (2, 2, 2)
    out = export_animation([pv.Sphere(), pv.Cube()], c, tmp_path / "a.mp4")
    frames = iio.imread(out)
    assert frames.shape[1:] == (48, 64, 3) and len(frames) == 5


def test_fixed_camera_and_rotation_render_differently(tmp_path):
    fixed = export_animation([pv.Cube()], _cfg(), tmp_path / "f.gif",
                             fixed_camera=CameraPose((4, 4, 4), (0, 0, 0), (0, 0, 1)))
    im = Image.open(fixed)
    # Cámara fija sin transformación: fotogramas idénticos, que Pillow funde en
    # uno solo conservando la duración total (1 s).
    assert im.n_frames == 1 and im.info["duration"] == 1000
    rot = Image.open(export_animation([pv.Cube()], _cfg(camera_mode=CameraMode.ROTATION), tmp_path / "r.gif"))
    rot.seek(0); a = np.array(rot.convert("RGB"))
    rot.seek(2); b = np.array(rot.convert("RGB"))
    assert not np.array_equal(a, b)


def test_cancel_removes_partial_file(tmp_path):
    out = tmp_path / "c.mp4"
    with pytest.raises(ExportCancelled):
        export_animation([pv.Sphere()], _cfg(), out, progress=lambda d, t: d < 2)
    assert not out.exists()


def test_mp4_rejects_odd_resolution(tmp_path):
    with pytest.raises(ValueError):
        export_animation([pv.Sphere()], AnimationConfig(width=65, height=48), tmp_path / "x.mp4")


def test_transparent_gif_has_transparent_pixels(tmp_path):
    c = _cfg(camera_mode=CameraMode.ROTATION, transparent_background=True)
    im = Image.open(export_animation([pv.Cube()], c, tmp_path / "t.gif"))
    assert im.info["transparency"] == 255
    im.seek(2)
    alpha = np.array(im.convert("RGBA"))[..., 3]
    assert (alpha == 0).any() and (alpha == 255).any()


def test_transparent_webm_keeps_alpha(tmp_path):
    import subprocess
    import imageio_ffmpeg
    c = _cfg(camera_mode=CameraMode.ROTATION, transparent_background=True)
    out = export_animation([pv.Cube()], c, tmp_path / "t.webm")
    png = tmp_path / "f.png"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                    "-c:v", "libvpx-vp9", "-i", str(out), "-frames:v", "1", str(png)], check=True)
    alpha = np.array(Image.open(png))[..., 3]
    assert (alpha == 0).any() and (alpha == 255).any()


def test_opaque_webm(tmp_path):
    import imageio.v3 as iio
    out = export_animation([pv.Sphere()], _cfg(), tmp_path / "o.webm")
    assert iio.imread(out).shape[1:] == (48, 64, 3)


def test_mp4_rejects_transparency(tmp_path):
    with pytest.raises(ValueError, match="transparente"):
        export_animation([pv.Sphere()], _cfg(transparent_background=True), tmp_path / "x.mp4")
    assert not (tmp_path / "x.mp4").exists()


def test_render_single_frame_matches_export(tmp_path):
    from visualizador3d.exporter import render_frames, render_single_frame
    c = _cfg(camera_mode=CameraMode.ROTATION)
    frames = list(render_frames([pv.Cube()], c))
    assert np.array_equal(render_single_frame([pv.Cube()], c, 3), frames[3])
