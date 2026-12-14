import numpy as np
import pytest

from visualizador3d.animation import (
    AnimationConfig, CameraMode, CameraPose, RotationSettings, TransformSettings,
    linear_time, loop_time, rotation_camera, sequence_index, trajectory_camera,
    transform_bounds, transform_matrix,
)

BOUNDS = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)


def test_total_frames_and_validation():
    c = AnimationConfig(fps=24, duration_s=2.5)
    assert c.total_frames == 60
    c.camera_mode = CameraMode.TRAJECTORY
    with pytest.raises(ValueError):
        c.validate()


def test_times():
    assert linear_time(0, 10) == 0 and linear_time(9, 10) == 1
    assert loop_time(9, 10) < 1


def test_sequence_index_stretches_over_duration():
    idx = [sequence_index(f, 10, 5) for f in range(10)]
    assert idx == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    idx = [sequence_index(f, 3, 6) for f in range(3)]
    assert idx == [0, 2, 4]


@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
def test_rotation_orbits_center_at_constant_distance(axis):
    s = RotationSettings(axis=axis, turns=1, elevation_deg=0)
    poses = [rotation_camera(BOUNDS, s, t) for t in np.linspace(0, 1, 9)]
    dists = [np.linalg.norm(p.position) for p in poses]
    assert np.allclose(dists, dists[0])
    # Con elevación 0 la cámara queda en el plano perpendicular al eje.
    k = "XYZ".index(axis)
    assert all(abs(p.position[k]) < 1e-9 for p in poses)
    assert np.allclose(poses[0].position, poses[-1].position)


def test_rotation_direction():
    a = rotation_camera(BOUNDS, RotationSettings(clockwise=False, elevation_deg=0), 0.25)
    b = rotation_camera(BOUNDS, RotationSettings(clockwise=True, elevation_deg=0), 0.25)
    assert np.allclose(np.array(a.position)[:2], -np.array(b.position)[:2])


def test_trajectory_hits_keyframes_and_keeps_distance():
    k = [
        CameraPose((5, 0, 0), (0, 0, 0), (0, 0, 1)),
        CameraPose((0, 5, 0), (0, 0, 0), (0, 0, 1)),
        CameraPose((0, 0, 5), (0, 0, 0), (0, 1, 0)),
    ]
    assert np.allclose(trajectory_camera(k, 0).position, k[0].position)
    assert np.allclose(trajectory_camera(k, 0.5).position, k[1].position)
    assert np.allclose(trajectory_camera(k, 1).position, k[2].position)
    mid = trajectory_camera(k, 0.25)
    assert np.isclose(np.linalg.norm(mid.position), 5)  # orbita, no atraviesa


def test_transform_matrix_interpolates_about_center():
    s = TransformSettings(enabled=True, scale_end=(2, 2, 2), translation_end=(10, 0, 0),
                          rotation_end_deg=(0, 0, 90))
    c = np.array([1.0, 1.0, 1.0])
    assert np.allclose(transform_matrix(s, c, 0), np.eye(4))
    m = transform_matrix(s, c, 1)
    assert np.allclose(m @ [*c, 1], [11, 1, 1, 1])  # el centro solo se traslada
    assert np.allclose(m[:3, :3] @ [1, 0, 0], [0, 2, 0])  # rota 90° en Z y escala x2
    assert np.allclose(transform_matrix(TransformSettings(), c, 1), np.eye(4))


def test_transform_bounds():
    m = np.eye(4)
    m[:3, 3] = (5, 0, 0)
    assert np.allclose(transform_bounds(BOUNDS, m), (4, 6, -1, 1, -1, 1))


def test_closest_point_on_axis_follows_cursor():
    from visualizador3d.animation import closest_point_on_axis
    camera = np.array([300.0, 200.0, 100.0])
    target = np.array([10.0, 0.0, 37.0])  # punto del eje Z que pasa por (10, 0, 5)
    p = closest_point_on_axis(np.array([10.0, 0, 5]), np.array([0.0, 0, 1]), camera, target - camera)
    assert np.allclose(p, target)
