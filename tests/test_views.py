import numpy as np
import pytest
import pyvista as pv

from visualizador3d.animation import AnimationConfig, interpolate_rotation, rotation_matrix_xyz
from visualizador3d.exporter import SceneAnimator, render_single_frame
from visualizador3d.scene import (
    Placement, Scene, SceneNode, frustum_touches, node_from_pieces, placement_tracks, placements_at,
)


def _scene():
    a = SceneNode("a", frames=[pv.Cube()])
    g = node_from_pieces("g", [("p", pv.Cube()), ("q", pv.Cube(center=(0, 2, 0)))])
    return Scene([a, g])


@pytest.mark.parametrize("a, b", [
    ((0, 0, 0), (0, 0, 90)), ((0, 0, 170), (0, 0, -170)), ((10, 20, 30), (-40, 60, 100)),
    ((0, 0, 0), (180, 0, 0)), ((0, 0, 0), (0, 0, 180)), ((30, 0, 0), (30, 0, 0)),
])
def test_interpolate_rotation(a, b):
    ra, rb = (rotation_matrix_xyz(np.array(v, float)) for v in (a, b))
    assert np.allclose(interpolate_rotation(ra, rb, 0), ra, atol=1e-6)
    assert np.allclose(interpolate_rotation(ra, rb, 1), rb, atol=1e-6)
    mid = interpolate_rotation(ra, rb, 0.5)
    assert np.allclose(mid @ mid.T, np.eye(3), atol=1e-9)
    assert np.allclose(ra.T @ mid, mid.T @ rb, atol=1e-6)  # mismo giro en cada mitad


def test_rotation_takes_shortest_way():
    tracks = {1: [Placement(rotation_deg=(0, 0, 170)), Placement(rotation_deg=(0, 0, -170))]}
    assert np.isclose(abs(placements_at(tracks, 0.5)[1].rotation_deg[2]), 180)


def test_tracks_only_include_what_changes_and_fill_gaps():
    still, p0, p1 = Placement((1, 1, 1)), Placement(), Placement((4, 0, 0))
    views = [{1: still, 2: p0}, {1: still, 2: p1, 3: p0}, {1: still, 2: p1, 3: p1}, {1: still, 2: p0}]
    tracks = placement_tracks(views)
    assert set(tracks) == {2, 3}
    assert tracks[3] == [p0, p0, p1, p1]


def test_pieces_go_through_every_view():
    s = _scene()
    a, g = s.roots
    views = [s.placements()]
    a.placement = Placement((0, 0, 6))
    views.append(s.placements())
    g.placement = Placement((3, 0, 0))
    views.append(s.placements())
    s.set_placements(views[0])
    assert a.placement == Placement()
    anim = SceneAnimator(s, AnimationConfig(piece_views=views))

    def z(t):
        return a.world_matrix(t, placements=anim.placements(t))[2, 3]

    assert np.allclose([z(0), z(0.25), z(0.5), z(1)], [0, 3, 6, 6])
    assert np.isclose(g.children[0].world_matrix(1, placements=anim.placements(1))[0, 3], 3)
    # el encuadre incluye las posiciones extremas
    assert np.isclose(anim.bounds[5], 6.5) and np.isclose(anim.bounds[1], 3.5)


def test_render_with_piece_views():
    s = _scene()
    views = [s.placements()]
    s.roots[0].placement = Placement((0, 0, 3))
    views.append(s.placements())
    c = AnimationConfig(fps=5, duration_s=1, width=64, height=48, piece_views=views)
    assert not np.array_equal(render_single_frame(s, c, 0), render_single_frame(s, c, 4))


def test_locked_nodes_are_not_editable():
    s = _scene()
    a, g = s.roots
    p, q = g.children
    everything = [a.id, g.id]
    assert s.editable(everything) == [a, g]
    p.locked = True
    assert s.editable(everything) == [a, q]  # del grupo, solo lo libre
    g.locked = True
    assert s.editable(everything) == [a] and s.editable([q.id]) == []
    assert q.effective_locked() and not q.locked
    restored = Scene.from_snapshot(s.snapshot())
    assert [n.locked for n in restored.walk()] == [False, True, True, False]


def test_frustum_touches():
    def box(x0, x1, y0, y1):
        """Volumen recto que atraviesa la escena a lo largo de Z."""
        return np.array([[x, y, z, 1.0] for x, y in ((x0, y0), (x0, y1), (x1, y0), (x1, y1))
                         for z in (50.0, -50.0)])

    cube, here = pv.Cube(), np.eye(4)
    assert frustum_touches(cube, here, box(-2, 2, -2, 2))  # encierra todo
    assert frustum_touches(cube, here, box(0.4, 2, 0.4, 2))  # solo una esquina
    assert frustum_touches(cube, here, box(-0.1, 0.1, -0.1, 0.1))  # dentro de una cara
    assert not frustum_touches(cube, here, box(1, 2, -2, 2))
    moved = Placement((5, 0, 0), (0, 0, 45), (2, 2, 2)).matrix(np.zeros(3))
    assert frustum_touches(cube, moved, box(6.2, 7, -0.1, 0.1))  # la punta del cubo girado
    assert not frustum_touches(cube, moved, box(6.0, 7, 0.9, 2))  # su caja sí, el cubo no
