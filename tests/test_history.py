import numpy as np
import pytest
import pyvista as pv

from visualizador3d.animation import (
    STANDARD_VIEWS, CameraPose, bounds_center, is_standard_view, standard_view_camera,
)
from visualizador3d.history import History
from visualizador3d.scene import Placement, Scene, SceneNode, move_nodes, node_from_pieces


def _center(node):
    return bounds_center(node.world_bounds(animated=False))


def _scene():
    s = Scene()
    s.add_on_ground(SceneNode("a", frames=[pv.Cube()]))
    s.add_on_ground(node_from_pieces("g", [("p", pv.Cube()), ("q", pv.Cube(center=(0, 2, 0)))]))
    return s


def test_history_undo_redo_and_branching():
    h = History(0)
    assert not h.can_undo and h.undo() is None and h.redo() is None
    assert not h.commit(0)  # sin cambios no se agrega un paso
    h.commit(1)
    h.commit(2)
    assert h.undo() == 1 and h.undo() == 0 and not h.can_undo
    assert h.redo() == 1
    h.commit(5)  # un cambio nuevo descarta lo que se podía rehacer
    assert not h.can_redo and h.undo() == 1


def test_history_limit():
    h = History(0, limit=3)
    for i in range(1, 10):
        h.commit(i)
    assert [h.undo(), h.undo(), h.undo(), h.undo()] == [8, 7, 6, None]


def test_snapshot_restores_scene_and_does_not_change_with_it():
    s = _scene()
    before = s.snapshot()
    assert before == s.snapshot()
    group = s.roots[1]
    group.placement.translation = (9, 9, 9)
    group.children[0].color = "#ff0000"
    s.remove(s.roots[0])
    assert s.snapshot() != before
    restored = Scene.from_snapshot(before)
    assert restored.snapshot() == before
    assert [n.name for n in restored.walk()] == ["a", "g", "p", "q"]
    assert restored.roots[1].id == group.id and restored.roots[1].children[0].parent is restored.roots[1]
    assert restored.all_leaves()[1].frames[0] is group.children[0].frames[0]  # malla compartida


def test_topmost_skips_pieces_of_selected_groups():
    s = _scene()
    a, g = s.roots
    p, q = g.children
    assert s.topmost([q.id, a.id, g.id]) == [a, g]
    assert s.topmost([q.id, a.id]) == [a, q]


def test_move_nodes_moves_all_by_the_same_world_offset():
    s = _scene()
    a, g = s.roots
    p, q = g.children
    g.placement = Placement((1, 0, 0), (0, 0, 90), (2, 2, 2))  # padre rotado y escalado
    p.placement = Placement(rotation_deg=(0, 0, 270))
    before = [_center(n) for n in (a, p, q)]
    delta = np.eye(4)
    delta[:3, 3] = (1, 2, 3)
    move_nodes([a, p], delta)
    assert np.allclose(_center(a) - before[0], (1, 2, 3))
    assert np.allclose(_center(p) - before[1], (1, 2, 3))
    assert np.allclose(_center(q), before[2])
    assert p.placement.rotation_deg == (0, 0, 270)


def test_move_nodes_rotates_around_common_center():
    s = Scene()
    a = SceneNode("a", frames=[pv.Cube(center=(-2, 0, 0))])
    b = SceneNode("b", frames=[pv.Cube(center=(2, 0, 0))])
    s.roots += [a, b]
    quarter = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    move_nodes([a, b], quarter)
    assert np.allclose(_center(a), (0, -2, 0)) and np.allclose(_center(b), (0, 2, 0))


@pytest.mark.parametrize("name", STANDARD_VIEWS)
def test_standard_views(name):
    pose = standard_view_camera(name, (1, 2, 3), 10.0)
    assert np.isclose(np.linalg.norm(np.subtract(pose.position, pose.focal_point)), 10)
    assert [n for n in STANDARD_VIEWS if is_standard_view(pose, n)] == [name]
    # desplazar conserva la vista; rotar no
    panned = CameraPose(tuple(np.add(pose.position, 5)), tuple(np.add(pose.focal_point, 5)), pose.view_up)
    assert is_standard_view(panned, name)
    rotated = CameraPose(tuple(np.add(pose.position, (1, 1, 2))), pose.focal_point, pose.view_up)
    assert not is_standard_view(rotated, name)
