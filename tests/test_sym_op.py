import importlib

import numpy as np
import pytest

from pointgroup.sym_op import check_symmetry, check_symmetry2, get_diff, get_matelem


def test_import():
    importlib.import_module('pointgroup.sym_op')


def test_get_diff_does_not_mutate_position_and_uses_cell_vectors():
    position = np.array([0.25, 0.5, 0.75])
    cell = np.diag([2.0, 3.0, 4.0])

    images = get_diff(position, cell)

    assert np.array_equal(position, [0.25, 0.5, 0.75])
    assert any(np.allclose(image, [2.25, 0.5, 0.75]) for image in images)


def test_get_matelem_treats_zero_amplitudes_as_equal():
    assert get_matelem([np.zeros(3)], np.zeros(3), 0.0, 0.0) == 1


def test_check_symmetry_requires_a_consistent_sign_for_all_sites():
    amplitudes = {
        (0.0, 0.0, 0.0): 1.0,
        (0.5, 0.0, 0.0): 2.0,
    }

    assert check_symmetry(amplitudes, dict(reversed(list(amplitudes.items())))) == 1
    assert check_symmetry(amplitudes, {
        (0.5, 0.0, 0.0): -2.0,
        (0.0, 0.0, 0.0): -1.0,
    }) == -1
    assert check_symmetry(amplitudes, {
        (0.5, 0.0, 0.0): -2.0,
        (0.0, 0.0, 0.0): 1.0,
    }) == 0


def test_check_symmetry_rejects_mismatched_site_counts():
    with pytest.raises(ValueError, match="equal sizes"):
        check_symmetry({(0.0, 0.0, 0.0): 1.0}, {})


def test_check_symmetry_ignores_zero_amplitudes_when_determining_sign():
    amplitudes = {
        (0.0, 0.0, 0.0): 0.0,
        (0.5, 0.0, 0.0): 1.0,
    }
    transformed = {
        (0.0, 0.0, 0.0): 0.0,
        (0.5, 0.0, 0.0): -1.0,
    }

    assert check_symmetry(amplitudes, transformed) == -1


def test_check_symmetry2_handles_zero_amplitudes_and_size_mismatch():
    amplitudes = {
        (0.0, 0.0, 0.0): 0.0,
        (0.5, 0.0, 0.0): 1.0,
    }

    assert check_symmetry2(amplitudes, amplitudes.copy()) == 2
    with pytest.raises(ValueError, match="equal sizes"):
        check_symmetry2(amplitudes, {(0.0, 0.0, 0.0): 0.0})
