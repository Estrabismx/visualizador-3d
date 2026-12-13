import numpy as np
import pytest
import pyvista as pv
from PIL import Image

from visualizador3d.animation import AnimationConfig, CameraMode, CameraPose
from visualizador3d.exporter import ExportCancelled, export_animation
from visualizador3d.loader import list_sequence, load_mesh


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
