import numpy as np
import trimesh
import yourdfpy

def rot(theta: float, axis: int = 0) -> np.ndarray:
    if axis == 0:
        # x-axis
        return np.array([
            [1, 0, 0],
            [0, np.cos(theta), -np.sin(theta)],
            [0, np.sin(theta), np.cos(theta)]
        ])
    elif axis == 1:
        # y-axis
        return np.array([
            [np.cos(theta), 0, np.sin(theta)],
            [0, 1, 0],
            [-np.sin(theta), 0, np.cos(theta)]
        ])
    elif axis == 2:
        # z-axis
        return np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1]
        ])
    else:
        raise ValueError(f"Invalid axis: {axis}")

def main():
    robot = yourdfpy.URDF.load("./dataset/4094/mobility.urdf")
    l02base: np.ndarray = robot.get_transform(frame_to = "base", frame_from = "link_0")
    l02l1: np.ndarray = robot.get_transform(frame_to = "link_1", frame_from = "link_0")
    l12base: np.ndarray = robot.get_transform(frame_to = "base", frame_from = "link_1")
    print(f"link_0 to base:\n{l02base}")
    print(f"link_0 to link_1:\n{l02l1}")
    print(f"link_1 to base:\n{l12base}")
    print(f"final:\n{l02l1 @ l12base}")

    # print(type(robot.joint_map["joint_1"]))

if __name__ == "__main__":
    main()