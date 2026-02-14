import numpy as np

def rot(theta: float, axis: int = 0) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    if axis == 0: return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1: return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    if axis == 2: return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    raise ValueError(f"Invalid axis: {axis}")

def to_homogeneous(T: np.ndarray) -> np.ndarray:
    last_row = np.zeros((1, T.shape[1]))
    T_last_row = np.concatenate([T, last_row], axis=0)
    last_col = np.zeros((T_last_row.shape[0], 1))
    last_col[-1, 0] = 1
    T_last_col = np.concatenate([T_last_row, last_col], axis=1)
    return T_last_col

def main():
    # 1. Calculate Rotation (RPY -> Fixed Z, Y, X)
    # URDF RPY is Extrinsic (fixed axis) x-y-z, which is computed as R = Rz * Ry * Rx
    Rx = rot(1.570796326794897, axis=0)
    Ry = rot(0, axis=1)
    Rz = rot(-1.570796326794897, axis=2)
    R_matrix = Rz @ Ry @ Rx

    # 2. Define Translation Vector (from URDF xyz)
    t_vector = np.array([0.10604900000000006, 0.12542636478805974, -0.10228872339282072])

    # 3. Construct the Parent-to-Child Matrix (link_1 -> link_0)
    # Do not use R @ T. Construct directly.
    l1_to_l0 = np.eye(4)
    l1_to_l0[:3, :3] = R_matrix
    l1_to_l0[:3, 3] = t_vector

    # 4. Invert to get Child-to-Parent (link_0 -> link_1)
    # The inverse of a homogeneous transform [R|t] is [R.T | -R.T * t]
    l0_to_l1 = np.linalg.inv(l1_to_l0)

    print(f"link_0 to link_1 (Manual):\n{l0_to_l1}")

    R = to_homogeneous(R_matrix)
    T = np.eye(4); T[:3, 3] = t_vector
    print(f"mine:\n{np.linalg.inv(R @ T)}")

if __name__ == "__main__":
    main()