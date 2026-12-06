import numpy as np
import pytest

from pointgroup.pglib.judge_pg_sym_op import classify_symmetry_operation


def test_classifies_c2_about_axis_independent_of_eigenvector_sign(monkeypatch):
    matrix = np.diag([1.0, -1.0, -1.0])
    eigenvalues = np.array([1.0, -1.0, -1.0])
    eigenvectors = np.diag([-1.0, 1.0, 1.0])
    monkeypatch.setattr(
        np.linalg,
        "eig",
        lambda _: (eigenvalues, eigenvectors),
    )

    operation, _ = classify_symmetry_operation(matrix, principal_axis="z")

    assert operation == "C2_1(x)"


def test_classifies_near_orthogonal_rotation_with_tolerance():
    matrix = np.array([
        [1e-8, -1.0, 0.0],
        [1.0, 1e-8, 0.0],
        [0.0, 0.0, 1.0],
    ])

    operation, _ = classify_symmetry_operation(matrix)

    assert operation == "C4(z)"


def test_rejects_invalid_matrices_and_principal_axes():
    with pytest.raises(ValueError, match="orthogonal"):
        classify_symmetry_operation(np.diag([2.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="principal_axis"):
        classify_symmetry_operation(np.eye(3), principal_axis="a")
