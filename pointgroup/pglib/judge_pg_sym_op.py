import numpy as np
from itertools import permutations, product
import math

def generate_all_representation_matrices(n=3):
    """Generate all n-dimensional representation matrices for symmetry operations."""
    matrices = []
    for perm in permutations(range(n)):
        for signs in product([1, -1], repeat=n):
            matrix = np.zeros((n, n), dtype=int)
            for i in range(n):
                matrix[i, perm[i]] = signs[i]
            matrices.append(matrix)
    return matrices

def get_rotation_axis_and_angle(matrix):
    """Find the rotation axis and angle."""
    # A real eigenvector with eigenvalue 1 gives the rotation axis.
    matrix = np.asarray(matrix, dtype=float)
    eigenvals, eigenvecs = np.linalg.eig(matrix)
    
    # Find an eigenvalue close to 1.
    axis = None
    for i, val in enumerate(eigenvals):
        if abs(val - 1) < 1e-6:  # Real eigenvalue equal to 1.
            axis = eigenvecs[:, i].real
            break
    
    if axis is not None:
        # Normalize the axis.
        axis = axis / np.linalg.norm(axis)
        
        cosine = np.clip((np.trace(matrix) - 1) / 2, -1.0, 1.0)
        angle = math.degrees(math.acos(cosine))
        
        return axis, angle
    
    return None, None

def get_mirror_plane_normal(matrix):
    """Find the normal vector of the mirror plane."""
    # The eigenvector with eigenvalue -1 is the mirror-plane normal.
    matrix = np.asarray(matrix, dtype=float)
    eigenvals, eigenvecs = np.linalg.eig(matrix)
    
    for i, val in enumerate(eigenvals):
        if abs(val + 1) < 1e-6:  # Eigenvalue equal to -1.
            normal = eigenvecs[:, i].real
            return normal / np.linalg.norm(normal)
    
    return None

def classify_symmetry_operation(matrix, principal_axis='z'):
    """Classify a symmetry operation.
    
    Args:
        matrix: Symmetry-operation matrix.
        principal_axis: Principal rotation axis ('x', 'y', or 'z').
    """
    matrix = np.asarray(matrix, dtype=float)
    axis_names = ['x', 'y', 'z']
    if principal_axis not in axis_names:
        raise ValueError("principal_axis must be 'x', 'y', or 'z'.")
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("Expected a finite 3x3 symmetry-operation matrix.")

    det = np.linalg.det(matrix)
    if (
        not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6, rtol=0)
        or not np.isclose(abs(det), 1.0, atol=1e-6, rtol=0)
    ):
        raise ValueError("Expected a 3x3 orthogonal symmetry-operation matrix.")

    trace = np.trace(matrix)
    principal_axis_idx = axis_names.index(principal_axis)
    
    # Identity operation.
    if np.allclose(matrix, np.eye(3)):
        return "E", "Identity"
    
    # Inversion center.
    if np.allclose(matrix, -np.eye(3)):
        return "i", "Inversion center"
    
    # Positive determinant indicates a rotation.
    if det > 0:
        axis, angle = get_rotation_axis_and_angle(matrix)
        
        if axis is not None:
            # Determine the principal-axis direction.
            axis_abs = np.abs(axis)
            main_axis_idx = np.argmax(axis_abs)
            axis_name = axis_names[main_axis_idx]
            
            # Classify the operation based on its rotation angle.
            if np.isclose(angle, 180, atol=1e-6, rtol=0):
                # Distinguish rotations about the principal axis.
                if main_axis_idx == principal_axis_idx:
                    return f"C2({axis_name})", f"180° rotation around principal {axis_name}-axis; {axis}"
                else:
                    if np.isclose(axis_abs[main_axis_idx], 1, atol=1e-6, rtol=0):
                        return f"C2_1({axis_name})", f"180° rotation around {axis_name}-axis (perpendicular to principal axis) {axis}"
                    else:
                        return f"C2_2({axis_name})", f"180° rotation around {axis_name}-axis (perpendicular to principal axis) {axis}"
            elif np.isclose(angle, 120, atol=1e-6, rtol=0):
                return f"C3({axis_name})", f"120° rotation around {axis_name}-axis"
            elif np.isclose(angle, 90, atol=1e-6, rtol=0):
                return f"C4({axis_name})", f"90° rotation around {axis_name}-axis"
            elif np.isclose(angle, 60, atol=1e-6, rtol=0):
                return f"C6({axis_name})", f"60° rotation around {axis_name}-axis"
            else:
                if np.isclose(trace, -1, atol=1e-6, rtol=0):
                    return f"C2({axis_name})", f"{angle:.1f}° rotation around {axis_name}-axis"
                if np.isclose(trace, 0, atol=1e-6, rtol=0):
                    return f"C3({axis_name})", f"{angle:.1f}° rotation around {axis_name}-axis"
                if np.isclose(trace, 1, atol=1e-6, rtol=0):
                    return f"C4({axis_name})", f"{angle:.1f}° rotation around {axis_name}-axis"
                if np.isclose(trace, 2, atol=1e-6, rtol=0):
                    return f"C6({axis_name})", f"{angle:.1f}° rotation around {axis_name}-axis"
    
    # Negative determinant indicates an operation involving inversion.
    elif det < 0:
        # Classify mirror operations.
        if np.isclose(trace, 1, atol=1e-6, rtol=0):  # Sigma operation.
            normal = get_mirror_plane_normal(matrix)
            if normal is not None:
                normal_abs = np.abs(normal)
                main_idx = np.argmax(normal_abs)
                if abs(normal_abs[main_idx]) < 0.9:
                    main_idx = None
                # Classify according to the principal axis.
                if main_idx == 0:  # The normal is along x, so the plane is yz.
                    if principal_axis == 'x':
                        return "sigmah(yz)", "Horizontal mirror plane (yz-plane)"
                    else:
                        return "sigmav(yz)", "Vertical mirror plane (yz-plane)"
                elif main_idx == 1:  # The normal is along y, so the plane is xz.
                    if principal_axis == 'y':
                        return "sigmah(xz)", "Horizontal mirror plane (xz-plane)"
                    else:
                        return "sigmav(xz)", "Vertical mirror plane (xz-plane)"
                elif main_idx == 2:  # The normal is along z, so the plane is xy.
                    if principal_axis == 'z':
                        return "sigmah(xy)", "Horizontal mirror plane (xy-plane)"
                    else:
                        return "sigmav(xy)", "Vertical mirror plane (xy-plane)"
                else:
                    # Handle diagonal mirror planes.
                    return "sigmad", "Dihedral mirror plane"
        
        # Classify rotation-reflection operations.
        elif np.isclose(trace, -1, atol=1e-6, rtol=0):  # S4 operation.
            # Find the rotation-reflection axis.
            # axis, _ = get_rotation_axis_and_angle(-matrix)  # Extract the rotational part from -matrix.
            # if axis is not None:
            #     axis_abs = np.abs(axis)
            #     main_axis_idx = np.argmax(axis_abs)
            #     axis_names = ['x', 'y', 'z']
            #     axis_name = axis_names[main_axis_idx]
            #     return f"S4({axis_name})", f"90° rotation-reflection around {axis_name}-axis"
            return "S4", "90° rotation-reflection"
            
        elif np.isclose(trace, 0, atol=1e-6, rtol=0):
            return "S6", "60° rotation-reflection"

        elif np.isclose(trace, -2, atol=1e-6, rtol=0):
            return "S3", "120° rotation-reflection"
    
    # return "Unknown", "Unclassified operation"
    raise ValueError(f"Invalid representation matrix: {matrix}")

def analyze_all_operations(principal_axis='z'):
    """Analyze all symmetry operations.
    
    Args:
        principal_axis: Principal rotation axis ('x', 'y', or 'z').
    """
    matrices = generate_all_representation_matrices(3)
    
    # Classify the operations.
    operations = {}
    for matrix in matrices:
        op_name, description = classify_symmetry_operation(matrix, principal_axis)
        if op_name not in operations:
            operations[op_name] = []
        operations[op_name].append((matrix, description))
    
    # Display the results.
    print(f"Classification of all symmetry operations (Principal axis: {principal_axis})")
    print("=" * 70)
    
    for op_name, op_list in sorted(operations.items()):
        print(f"\n{op_name}: {len(op_list)} operations")
        print("-" * 40)
        
        for i, (matrix, description) in enumerate(op_list):
            print(f"  {i+1}. {description}")
            print(f"     Matrix:")
            for row in matrix:
                print(f"     {row}")
            # print()
    
    return operations

def find_operation_type(target_matrix, principal_axis='z'):
    """Determine the operation type for a given matrix."""
    op_name, description = classify_symmetry_operation(target_matrix, principal_axis)
    # print(f"Matrix:")
    # for row in target_matrix:
    #     print(f"  {row}")
    # print(f"Operation: {op_name}")
    # print(f"Description: {description}")
    return op_name, description

def compare_principal_axes():
    """Compare classifications using different principal axes."""
    matrices = generate_all_representation_matrices(3)
    
    print("Comparison of mirror plane classifications:")
    print("=" * 60)
    
    # Extract mirror operations only.
    mirror_matrices = []
    for matrix in matrices:
        if np.linalg.det(matrix) < 0 and np.trace(matrix) == 1:
            mirror_matrices.append(matrix)
    
    for i, matrix in enumerate(mirror_matrices):
        print(f"\nMirror operation {i+1}:")
        print("Matrix:")
        for row in matrix:
            print(f"  {row}")
        
        for axis in ['x', 'y', 'z']:
            op_name, description = classify_symmetry_operation(matrix, axis)
            print(f"  Principal axis {axis}: {op_name}")
        print("-" * 30)


if __name__ == "__main__":
    # Analyze with the z-axis as the principal axis.
    print("Analysis with z-axis as principal axis:")
    operations_z = analyze_all_operations('z')
    
    # Compare mirror-plane classifications.
    print("\n" + "="*70)
    compare_principal_axes()
    
    # Summary statistics.
    print("\nSummary (Principal axis: z):")
    print("=" * 30)
    for op_name, op_list in sorted(operations_z.items()):
        print(f"{op_name}: {len(op_list)} operations")
    
    # Example classifications for specific matrices.
    print("\nExample classifications (Principal axis: z):")
    print("=" * 40)
    
    examples = [
        np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]]),
        np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]]),
        np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]]),
        np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]]),
        np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]]),
        np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]),  # σ(xz)
        np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])   # σ(yz)
    ]
    
    for i, matrix in enumerate(examples):
        print(f"\nExample {i+1}:")
        find_operation_type(matrix, 'z')