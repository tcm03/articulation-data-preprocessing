import os
import json
import time
import multiprocessing
import traceback
import sapien
import numpy as np

# Import your existing modules
# Ensure pm_render and pm_urdf are in the same directory or PYTHONPATH
from pm_render import render_part
from pm_urdf import load_partnet_urdf, flatten_urdf, save_urdf_custom, get_object_json

# --- CONFIGURATION ---
PARTNET_MOBILITY_PATH = "/data/minhtc/sapien/dataset"
PREPROCESSED_PM_PATH = "/data/minhtc/sapien/preprocessed_pm"
RENDER_WIDTH = 640
RENDER_HEIGHT = 480

# Tune this based on your GPU VRAM. 
# SAPIEN contexts are heavy. Start with 4, increase if VRAM allows.
NUM_WORKERS = 32

# --- WORKER GLOBALS ---
# These variables exist independently in each process
worker_scene = None
worker_camera = None
worker_loader = None
worker_intrinsics = None
worker_extrinsics = None

def init_worker():
    """
    Initializes the SAPIEN context unique to this worker process.
    This runs once when the process starts.
    """
    global worker_scene, worker_camera, worker_loader
    global worker_intrinsics, worker_extrinsics
    
    # 1. Create Scene
    worker_scene = sapien.Scene()
    worker_scene.set_timestep(1 / 100.0)
    
    worker_loader = worker_scene.create_urdf_loader()
    worker_loader.fix_root_link = True
    
    # 2. Lighting
    worker_scene.set_ambient_light([0.5, 0.5, 0.5])
    worker_scene.add_directional_light([0, 1, -1], [0.5, 0.5, 0.5], shadow=True)
    
    # 3. Camera Setup
    near, far = 0.1, 100
    cam_pos = np.array([-2, -2, 3])
    forward = -cam_pos / np.linalg.norm(cam_pos)
    left = np.cross([0, 0, 1], forward)
    left = left / np.linalg.norm(left)
    up = np.cross(forward, left)
    
    mat44 = np.eye(4)
    mat44[:3, :3] = np.stack([forward, left, up], axis=1)
    mat44[:3, 3] = cam_pos
    
    worker_camera = worker_scene.add_camera(
        name="camera", 
        width=RENDER_WIDTH, 
        height=RENDER_HEIGHT, 
        fovy=np.deg2rad(35), 
        near=near, 
        far=far
    )
    worker_camera.entity.set_pose(sapien.Pose(mat44))
    
    # Pre-calculate matrices to save later
    worker_intrinsics = worker_camera.get_intrinsic_matrix()
    worker_extrinsics = worker_camera.get_extrinsic_matrix()
    
    print(f"[Worker {os.getpid()}] SAPIEN Scene Initialized.")

def save_camera(json_path: str, camera_intrinsics, camera_extrinsics):
    """Helper to append camera info to the JSON file."""
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        for key in data.keys():
            data[key]['camera_intrinsics'] = camera_intrinsics.tolist()
            data[key]['camera_extrinsics'] = camera_extrinsics.tolist()
        with open(json_path, 'w') as f:
            json.dump(data, f, indent=4)
    except Exception as e:
        print(f"Error saving camera info to {json_path}: {e}")

def process_item(object_id):
    """
    The main logic for processing a single object.
    Executed inside the worker process.
    """
    global worker_scene, worker_camera, worker_loader
    global worker_intrinsics, worker_extrinsics

    # Validate directory
    if not os.path.isdir(os.path.join(PARTNET_MOBILITY_PATH, object_id)):
        return None

    try:
        # Define paths
        urdf_path = os.path.join(PARTNET_MOBILITY_PATH, object_id, "mobility.urdf")
        
        # Output paths
        object_out_dir = os.path.join(PREPROCESSED_PM_PATH, object_id)
        os.makedirs(object_out_dir, exist_ok=True)
        
        urdf_output_path = os.path.join(object_out_dir, "mobility_flat.urdf")
        json_output_path = os.path.join(object_out_dir, "mobility_flat.json")
        render_output_path = os.path.join(object_out_dir, "render")
        os.makedirs(render_output_path, exist_ok=True)
        
        # Log path (Writing to separate files per object is safer in MP)
        # Or simply return the error string to main process
        error_log_path = os.path.join(render_output_path, "process_log.txt")

        # --- STEP 1: CPU Processing (URDF) ---
        # print(f"[{object_id}] Flattening URDF...")
        urdf = load_partnet_urdf(urdf_path)
        urdf = flatten_urdf(urdf)
        save_urdf_custom(urdf, urdf_output_path, urdf_path)
        get_object_json(urdf, json_output_path)
        
        # Save camera matrices
        save_camera(json_output_path, worker_intrinsics, worker_extrinsics)

        # --- STEP 2: GPU Processing (Render) ---
        # print(f"[{object_id}] Rendering...")
        result = render_part(
            scene=worker_scene, 
            camera=worker_camera,
            loader=worker_loader,
            object_id=object_id,
            urdf_path=urdf_path,
            output_path=render_output_path,
            error_log_path=error_log_path
        )
        
        if result:
            print(f"[{object_id}] Done.")
        return result

    except Exception as e:
        err_msg = f"[{object_id}] CRITICAL ERROR: {e}"
        print(err_msg)
        traceback.print_exc()
        return None

def main():
    start_time = time.time()
    
    # Prepare global paths
    results_path = os.path.join(PREPROCESSED_PM_PATH, "results.json")
    os.makedirs(PREPROCESSED_PM_PATH, exist_ok=True)
    
    # Get list of objects
    object_ids = sorted(os.listdir(PARTNET_MOBILITY_PATH))
    # Filter only directories if necessary to avoid passing junk to workers
    object_ids = [oid for oid in object_ids if os.path.isdir(os.path.join(PARTNET_MOBILITY_PATH, oid))]

    print(f"Starting Multiprocessing with {NUM_WORKERS} workers.")
    print(f"Found {len(object_ids)} objects to process.")

    results = []

    # Initialize Pool with specific worker initializer
    # 'spawn' is safer for GPU contexts but 'fork' (default on Linux) is faster.
    # If you get Vulkan/CUDA errors, try: multiprocessing.set_start_method('spawn')
    with multiprocessing.Pool(processes=NUM_WORKERS, initializer=init_worker) as pool:
        # imap_unordered is faster as it yields results as soon as they finish
        # chunksize helps reduce IPC overhead
        for result in pool.imap_unordered(process_item, object_ids, chunksize=1):
            if result is not None:
                results.append(result)
                
                # Periodic saving in Main Process (Safe)
                if len(results) % 10 == 0:
                    print(f"Progress: {len(results)}/{len(object_ids)} completed.")
                    with open(results_path, "w") as f:
                        json.dump(results, f, indent=4)

    # Final Save
    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)
    
    duration = time.time() - start_time
    print(f"Processing Complete. Total time: {duration:.2f}s")

if __name__ == "__main__":
    # Ensure this protects the entry point
    main()