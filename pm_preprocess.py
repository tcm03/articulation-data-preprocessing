import os
import json
from pm_render import render_part
from pm_urdf import load_partnet_urdf, flatten_urdf, save_urdf_custom, get_object_json
import sapien
import numpy as np

PARTNET_MOBILITY_PATH = "/data/minhtc/sapien/dataset"
PREPROCESSED_PM_PATH = "/data/minhtc/sapien/preprocessed_pm"
RENDER_WIDTH = 640
RENDER_HEIGHT = 480

def save_camera(json_path: str, camera_intrinsics, camera_extrinsics):
    with open(json_path, 'r') as f:
        data = json.load(f)
    for key in data.keys():
        data[key]['camera_intrinsics'] = camera_intrinsics.tolist()
        data[key]['camera_extrinsics'] = camera_extrinsics.tolist()
    with open(json_path, 'w') as f:
        json.dump(data, f, indent=4)

def main():
    
    error_log_path = os.path.join(PREPROCESSED_PM_PATH, "error_log.txt")
    results_path = os.path.join(PREPROCESSED_PM_PATH, "results.json")
    results = []

    print("Initializing Global Scene...")
    scene = sapien.Scene()
    scene.set_timestep(1 / 100.0)
    
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    
    scene.set_ambient_light([0.5, 0.5, 0.5])
    scene.add_directional_light([0, 1, -1], [0.5, 0.5, 0.5], shadow=True)
    
    # Camera Setup
    near, far = 0.1, 100
    cam_pos = np.array([-2, -2, 3])
    forward = -cam_pos / np.linalg.norm(cam_pos)
    left = np.cross([0, 0, 1], forward)
    left = left / np.linalg.norm(left)
    up = np.cross(forward, left)
    mat44 = np.eye(4)
    mat44[:3, :3] = np.stack([forward, left, up], axis=1)
    mat44[:3, 3] = cam_pos
    
    camera = scene.add_camera(
        name="camera", 
        width=RENDER_WIDTH, 
        height=RENDER_HEIGHT, 
        fovy=np.deg2rad(35), 
        near=near, 
        far=far
    )
    camera.entity.set_pose(sapien.Pose(mat44))
    print("Global Scene Ready.")

    intrinsic_matrix = camera.get_intrinsic_matrix()
    extrinsic_matrix = camera.get_extrinsic_matrix()

    object_ids = sorted(os.listdir(PARTNET_MOBILITY_PATH))
    
    # for object_id in ["44826", "103292", "100013"]:
    for object_id in object_ids:
        if not os.path.isdir(os.path.join(PARTNET_MOBILITY_PATH, object_id)):
            continue
        
        print(f"--- Processing Object: {object_id} ---")
        urdf_path = os.path.join(PARTNET_MOBILITY_PATH, object_id, "mobility.urdf")
        urdf_output_path = os.path.join(PREPROCESSED_PM_PATH, object_id, "mobility_flat.urdf")
        json_output_path = os.path.join(PREPROCESSED_PM_PATH, object_id, "mobility_flat.json")
        
        urdf = load_partnet_urdf(urdf_path)
        urdf = flatten_urdf(urdf)
        save_urdf_custom(urdf, urdf_output_path, urdf_path)
        get_object_json(urdf, json_output_path)
        save_camera(json_output_path, intrinsic_matrix, extrinsic_matrix)

        render_output_path = os.path.join(PREPROCESSED_PM_PATH, object_id, "render")
        os.makedirs(render_output_path, exist_ok=True)

        result = render_part(
            scene=scene, 
            camera=camera,
            loader=loader,
            object_id=object_id,
            urdf_path=urdf_path,
            output_path=render_output_path,
            error_log_path=error_log_path
        )
        
        if result is not None:
            results.append(result)
            
            # Periodically dump results to save progress
            if len(results) % 10 == 0:
                with open(results_path, "w") as f:
                    json.dump(results, f, indent=4)
    
    # Final save
    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)
    print("Processing Complete.")

if __name__ == "__main__":
    main()