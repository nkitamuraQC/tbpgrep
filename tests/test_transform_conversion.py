import numpy as np

from pointgroup.pglib.transform import from_o3, tr2o3


def test_lattice_rotation_converts_to_orthogonal_cartesian_matrix():
    lattice = np.array([
        [1.0, 0.0, 0.0],
        [0.5, np.sqrt(3.0) / 2.0, 0.0],
        [0.0, 0.0, 2.0],
    ])
    fractional_rotation = np.array([
        [0, -1, 0],
        [1, 1, 0],
        [0, 0, 1],
    ])

    cartesian_rotation = tr2o3(lattice, fractional_rotation)

    assert np.allclose(cartesian_rotation.T @ cartesian_rotation, np.eye(3))
    assert np.allclose(from_o3(lattice, cartesian_rotation), fractional_rotation)
