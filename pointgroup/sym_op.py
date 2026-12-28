import numpy as np
from itertools import product

def apply_sym_for_all(
    pos: np.ndarray, rot: np.ndarray, trans: np.ndarray
):  ## nsite, x, y, z
    return (np.dot(rot, pos.T) + trans).T


def apply_sym_single(
    pos: np.ndarray, rot: np.ndarray, trans: np.ndarray
):  ## nsite, x, y, z
    return np.dot(rot, pos) + trans


def apply_for_orb(amps_dict: dict, rot, trs):  ### dic[(x,y,z)] = amp
    transformed = {}
    for k, v in amps_dict.items():
        x, y, z = k
        amp = v
        coord = np.array([x, y, z])
        new_coord = apply_sym_single(coord, rot, trs)
        x, y, z = new_coord
        transformed[(x, y, z)] = amp
    return transformed

def get_diff(pos, cell):
    """Return periodic images of a position in fractional or Cartesian coordinates."""
    deltas = [-2, -1, 0, 1, 2]
    offsets = list(product(deltas, repeat=3))
    pos = np.asarray(pos, dtype=float)
    offsets = np.asarray(offsets, dtype=float)
    if cell is not None:
        cell = np.asarray(cell, dtype=float)
        if cell.shape != (3, 3):
            raise ValueError("cell must be a 3x3 matrix.")
        offsets = offsets @ cell
    return [pos + offset for offset in offsets]


def check_symmetry(amps_dict, transformed_dict, cell=None, tol=1e-6):
    if len(amps_dict) != len(transformed_dict):
        raise ValueError("The original and transformed amplitude maps must have equal sizes.")

    transformed_items = list(transformed_dict.items())
    matched_indices = set()
    symmetry_sign = None
    for k1, amp1 in amps_dict.items():
        k1 = np.array(k1)
        matching_indices = [
            index
            for index, (k2, _) in enumerate(transformed_items)
            if any(np.linalg.norm(k1 - pos) < tol for pos in get_diff(k2, cell))
        ]
        if len(matching_indices) != 1 or matching_indices[0] in matched_indices:
            return 0

        index = matching_indices[0]
        k2, amp2 = transformed_items[index]
        if abs(amp1) < tol and abs(amp2) < tol:
            matched_indices.add(index)
            continue

        sign = get_matelem(get_diff(k2, cell), k1, amp1, amp2, tol)
        if sign == 0 or (symmetry_sign is not None and sign != symmetry_sign):
            return 0
        symmetry_sign = sign
        matched_indices.add(index)

    return symmetry_sign if symmetry_sign is not None else 0


def check_symmetry2(amps_dict, transformed_dict, cell=None, tol=1e-6):
    if len(amps_dict) != len(transformed_dict):
        raise ValueError("The original and transformed amplitude maps must have equal sizes.")

    mat = np.zeros((len(amps_dict), len(transformed_dict)))
    for count1, (k1, amp1) in enumerate(amps_dict.items()):
        k1 = np.array(k1)
        for count2, (k2, amp2) in enumerate(transformed_dict.items()):
            all_pos = get_diff(k2, cell)
            mat[count1, count2] = get_matelem(all_pos, k1, amp1, amp2, tol)
    return np.trace(mat)

def get_matelem(all_pos, k1, amp1, amp2, tol=1e-6):
    for pos in all_pos:
        if np.linalg.norm(k1 - pos) < tol:
            if abs(amp1 - amp2) < tol:
                return 1
            if abs(amp1 + amp2) < tol:
                return -1
            return 0
    return 0