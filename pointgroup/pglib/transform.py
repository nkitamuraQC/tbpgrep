### Convert to the O(3) group: L*R*L^-1
import numpy as np


def tr2o3(cell, R):
    basis = np.asarray(cell, dtype=float).T
    basis_inv = np.linalg.inv(basis)
    return basis @ R @ basis_inv


def from_o3(cell, R):
    basis = np.asarray(cell, dtype=float).T
    basis_inv = np.linalg.inv(basis)
    return basis_inv @ R @ basis


import re

def normalize_symmetry_name(name):
    # Ignore case.
    name = name.lower()
    # Remove unnecessary characters.
    name = re.sub(r'[^\w\d\(\)\-\s]', '', name)
    # Replace consecutive whitespace with a single space.
    name = re.sub(r'\s+', ' ', name).strip()
    # Separate the operation name and axis (e.g. c4 (rotation around (001)) -> c4 (001)).
    m = re.match(r'(e|c\d+|s\d+|i|σ|sigma|sigmah|sigmad)(.*)', name)
    if not m:
        return name
    op = m.group(1)
    rest = m.group(2)

    # Extract the axis or plane.
    axis_match = re.search(r'\(([\d\-xyz\s]+)\)', rest)
    if axis_match:
        axis = axis_match.group(1).replace(' ', '')
    else:
        # Use an empty string when no axis is specified.
        axis = ''

    # Normalize sigma notation.
    if op in ['σ', 'sigma', 'sigmah', 'sigmad']:
        op = 'sigma'

    return f"{op}({axis})"


def is_similar_symmetry_name(name1, name2):
    n1 = normalize_symmetry_name(name1)
    n2 = normalize_symmetry_name(name2)
    return n1 == n2
