import numpy as np
import pytest
import pyvista as pv

from visualizador3d.animation import AnimationConfig, CameraMode, TransformSettings
from visualizador3d.exporter import SceneAnimator, export_animation, render_single_frame
from visualizador3d.loader import load_pieces
from visualizador3d.scene import (
    Placement, Scene, SceneNode, euler_xyz_from_matrix, node_from_pieces,
)
from visualizador3d.animation import rotation_matrix_xyz


@pytest.mark.parametrize("angles", [(10, 20, 30), (-45, 60, 170), (0, 90, 0), (30, -90, 0), (0, 0, 0)])
def test_euler_roundtrip(angles):
    r = rotation_matrix_xyz(np.array(angles, float))
    assert np.allclose(rotation_matrix_xyz(euler_xyz_from_matrix(r)), r, atol=1e-9)


def test_placement_roundtrip():
    pivot = np.array([1.0, 2.0, 3.0])
    p = Placement((5, -1, 2), (10, 20, 30), (2, 1, 0.5))
    q = Placement.from_matrix(p.matrix(pivot), pivot)
    assert np.allclose(q.matrix(pivot), p.matrix(pivot))
    assert np.allclose(q.translation, p.translation) and np.allclose(q.scale, p.scale)


def test_add_on_ground_places_side_by_side_on_floor():
    s = Scene()
    a = SceneNode("a", frames=[pv.Cube(center=(10, 10, 10))])
    b = SceneNode("b", frames=[pv.Sphere(radius=2, center=(-5, 3, -7))])
    s.add_on_ground(a)
    s.add_on_ground(b)
    ba, bb = a.world_bounds(), b.world_bounds()
    assert np.isclose(ba[4], 0) and np.isclose(bb[4], 0)  # apoyados en Z=0
    assert bb[0] > ba[1]  # b a la derecha de a, sin superponerse
    assert np.isclose((ba[2] + ba[3]) / 2, 0) and np.isclose((bb[2] + bb[3]) / 2, 0)


def test_group_moves_children_and_pieces_move_alone():
    g = node_from_pieces("archivo", [("p1", pv.Cube(center=(0, 0, 0))), ("p2", pv.Cube(center=(3, 0, 0)))])
    p1, p2 = g.children
    g.placement = Placement(translation=(0, 0, 10))
    assert np.isclose(p1.world_bounds()[4], 9.5) and np.isclose(p2.world_bounds()[4], 9.5)
    p2.placement = Placement(translation=(0, 5, 0))
    assert np.isclose(p2.world_bounds()[2], 4.5) and np.isclose(p1.world_bounds()[2], -0.5)
    # mover una pieza no cambia el pivote del grupo
    assert np.allclose(g.pivot(), (1.5, 0, 0))


def test_node_animation_is_relative_to_placement():
    n = SceneNode("n", frames=[pv.Cube()])
    n.placement = Placement(translation=(10, 0, 0))
    n.animation = TransformSettings(enabled=True, translation_end=(0, 0, 5))
    assert np.allclose(bounds_center(n.world_bounds(0.0)), (10, 0, 0))
    assert np.allclose(bounds_center(n.world_bounds(1.0)), (10, 0, 5))
    assert np.allclose(bounds_center(n.world_bounds(1.0, animated=False)), (10, 0, 0))


def bounds_center(b):
    b = np.asarray(b)
    return (b[0::2] + b[1::2]) / 2


def test_visibility_color_inheritance_duplicate_remove():
    s = Scene()
    g = node_from_pieces("g", [("a", pv.Cube()), ("b", pv.Sphere())])
    s.add_on_ground(g)
    a, b = g.children
    g.color = "#ff0000"
    b.color = "#00ff00"
    assert a.effective_color("#000000") == "#ff0000" and b.effective_color("#000000") == "#00ff00"
    g.visible = False
    assert s.is_empty
    g.visible = True
    clone = s.duplicate(a)
    assert clone.parent is g and len(g.children) == 3 and clone.frames[0] is a.frames[0]
    assert clone.world_bounds()[0] > a.world_bounds()[0]
    s.remove(a); s.remove(b); s.remove(clone)
    assert s.roots == []  # el grupo vacío también se quita


def test_load_pieces_glb_and_obj(tmp_path):
    import trimesh
    sc = trimesh.Scene()
    sc.add_geometry(trimesh.creation.box(), node_name="Caja", geom_name="caja")
    sc.add_geometry(trimesh.creation.icosphere(), node_name="Esfera", geom_name="esfera",
                    transform=trimesh.transformations.translation_matrix([3, 0, 0]))
    sc.export(tmp_path / "p.glb")
    sc.export(tmp_path / "p.obj")
    glb = dict(load_pieces(tmp_path / "p.glb"))
    assert set(glb) == {"Caja", "Esfera"} and np.isclose(glb["Esfera"].center[0], 3)
    obj = load_pieces(tmp_path / "p.obj")
    assert len(obj) == 2 and sorted(m.n_cells for _, m in obj) == [12, 1280]
    pv.Cube().save(tmp_path / "c.stl")
    assert [n for n, _ in load_pieces(tmp_path / "c.stl")] == ["c"]


def test_render_multi_object_scene_with_piece_animation(tmp_path):
    s = Scene()
    s.add_on_ground(SceneNode("a", frames=[pv.Cube()], color="#ff0000"))
    b = SceneNode("b", frames=[pv.Sphere()])
    b.animation = TransformSettings(enabled=True, translation_end=(0, 0, 3))
    s.add_on_ground(b)
    c = AnimationConfig(fps=5, duration_s=1, width=64, height=48, camera_mode=CameraMode.ROTATION)
    first = render_single_frame(s, c, 0)
    last = render_single_frame(s, c, 4)
    assert not np.array_equal(first, last)
    assert (first[..., 0] > 200).any()  # el cubo rojo se ve
    hidden = SceneNode("oculto", frames=[pv.Cone()], visible=False)
    s.add_on_ground(hidden)
    assert len(SceneAnimator(s, c).leaves) == 2
    out = export_animation(s, c, tmp_path / "e.gif")
    assert out.exists()
