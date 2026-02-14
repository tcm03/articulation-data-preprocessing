import os
import shutil
import json
import sapien
import numpy as np
from PIL import Image, ImageColor

# Configuration
PARTNET_MOBILITY_PATH = "./dataset"
PREPROCESSED_PM_PATH = "./preprocessed_pm"
RENDER_WIDTH = 640
RENDER_HEIGHT = 480

def render_scene_buffers(
    scene: sapien.wrapper.scene.Scene, 
    camera: sapien.pysapien.render.RenderCameraComponent, 
    asset: sapien.pysapien.physx.PhysxArticulation, 
    qpos: np.ndarray, 
    output_path: str, 
    filename_prefix: str,
    active_actor_ids: list = None
):
    """
    Renders RGB and 3-Class Segmentation.
    Colors:
    - Black (0,0,0): Background
    - Blue (100,100,200): Static Object Parts
    - Red (255,50,50): Active Moving Part
    """
    if active_actor_ids is None:
        active_actor_ids = []

    # 1. Set State & Render
    asset.set_qpos(qpos)
    scene.update_render()
    camera.take_picture() 
    
    # --- Save RGB ---
    rgba = camera.get_picture("Color")
    rgba_img = (rgba * 255).clip(0, 255).astype("uint8")
    rgba_pil = Image.fromarray(rgba_img)
    rgba_path = os.path.join(output_path, f"{filename_prefix}.png")
    rgba_pil.save(rgba_path)
    
    # --- Save Segmentation ---
    # Channel 0: Mesh ID, Channel 1: Actor (RenderBody) ID
    seg_labels = camera.get_picture("Segmentation")
    actor_ids = seg_labels[..., 1].astype(np.uint32) # [H, W]

    # Initialize Image with Background (Black)
    seg_colored = np.zeros((actor_ids.shape[0], actor_ids.shape[1], 3), dtype=np.uint8)

    # 1. Mask for the WHOLE object (Any ID > 0 is the object, 0 is background)
    object_mask = (actor_ids > 0)
    seg_colored[object_mask] = [100, 100, 200]  # Set entire object to Static Color (Blue-ish)

    # 2. Mask for the ACTIVE part
    # If we found valid visual IDs for the moving link, overwrite those pixels
    if active_actor_ids:
        # Create a boolean mask where the pixel ID matches ANY of the active IDs
        active_mask = np.isin(actor_ids, active_actor_ids)
        seg_colored[active_mask] = [255, 50, 50] # Set active part to Active Color (Red)

    seg_pil = Image.fromarray(seg_colored)
    seg_path = os.path.join(output_path, f"{filename_prefix}_seg.png")
    seg_pil.save(seg_path)
    
    print(f"Saved: {filename_prefix} | Active IDs: {active_actor_ids}")

def render_part(
    scene: sapien.wrapper.scene.Scene, 
    camera: sapien.pysapien.render.RenderCameraComponent,
    loader,
    object_id: str | int,
    urdf_path: str,
    output_path: str,
    error_log_path: str
):
    try:
        asset = loader.load(urdf_path)
    except Exception as e:
        print(f"Failed load: {e}")
        return None

    if not asset:
        return None

    try:
        active_joints = asset.get_active_joints()
        num_dof = asset.dof
        joint_limits = asset.get_qlimits() 
        
        # --- Fix Joint Limits ---
        for i, joint in enumerate(active_joints):
            if joint_limits[i, 0] <= -1e5 or joint_limits[i, 1] >= 1e5:
                if joint.type == "prismatic":
                    joint_limits[i] = np.array([0.0, 0.5])
                elif joint.type in ["continuous", "revolute", "revolute_unwrapped"]:
                    joint_limits[i] = np.array([0.0, np.pi])

        # --- Render 1: Rest State ---
        rest_qpos = joint_limits[:, 0].copy()
        render_scene_buffers(
            scene, camera, asset, rest_qpos, output_path, "rest", active_actor_ids=[]
        )
        
        # --- Render 2: Articulation Steps ---
        STEPS = 2
        for i, joint in enumerate(active_joints):
            if joint.type == "fixed":
                continue
            
            # -----------------------------------------------------------
            # FIXED SAPIEN 3 LOGIC FOR VISUAL IDS
            # -----------------------------------------------------------
            child_link = joint.get_child_link() 
            active_ids = []
            
            # Check if the child link entity exists
            if child_link and child_link.entity:
                # We need to confirm this entity has a visual component (RenderBody)
                # otherwise it's just a physics helper (invisible)
                has_visual = False
                for component in child_link.entity.components:
                    if isinstance(component, sapien.render.RenderBodyComponent):
                        has_visual = True
                        break
                
                # If it has visuals, the Segmentation "Actor ID" (Channel 1)
                # matches the Entity's 'per_scene_id'.
                if has_visual:
                    active_ids.append(child_link.entity.per_scene_id)

            # print(f"link {child_link.name} active IDs: {active_ids}")

            for step_idx in range(STEPS):
                if step_idx == 0: continue 
                
                alpha = step_idx / (STEPS - 1)            
                current_qpos = joint_limits[:, 0].copy()
                current_qpos[i] = joint_limits[i, 0] + alpha * (joint_limits[i, 1] - joint_limits[i, 0])
                
                filename = joint.name
                render_scene_buffers(
                    scene, camera, asset, current_qpos, output_path, filename, active_actor_ids=active_ids
                )

        result = {
            "object_id": object_id,
            "render_path": output_path,
        }
        return result

    except Exception as e:
        print(f"Error rendering object {object_id}: {e}")
        import traceback
        traceback.print_exc()
        with open(error_log_path, "a") as f:
            f.write(f"Error rendering object {object_id}: {e}\n")
        return None

    finally:
        scene.remove_articulation(asset)

def clean_render(path: str):
    """Deletes existing render folders to start fresh."""
    for filename in os.listdir(path):
        if not os.path.isdir(os.path.join(path, filename)):
            continue
        rm_dir = os.path.join(path, filename, "render")
        if os.path.exists(rm_dir):
            shutil.rmtree(rm_dir)
            print(f"Removed {rm_dir}")

def main():
    # clean_render(PARTNET_MOBILITY_PATH)
    # exit()
    error_log_path = os.path.join(PARTNET_MOBILITY_PATH, "error_log.txt")
    results_path = os.path.join(PARTNET_MOBILITY_PATH, "results.json")
    results = []

    # ------------------------------------------------------------------ #
    # 1. Global Initialization (Single Scene Pattern)
    # ------------------------------------------------------------------ #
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

    # print(f"intrinsics: {camera.get_intrinsic_matrix()}")
    # print(f"extrinsics: {camera.get_extrinsic_matrix()}")

    # ------------------------------------------------------------------ #
    # 2. Main Processing Loop
    # ------------------------------------------------------------------ #
    # os.listdir is arbitrary order; sort it for consistent debugging
    object_ids = sorted(os.listdir(PARTNET_MOBILITY_PATH))
    
    for object_id in object_ids:
        if not os.path.isdir(os.path.join(PARTNET_MOBILITY_PATH, object_id)):
            continue
        
        print(f"--- Processing Object: {object_id} ---")
        urdf_path = f"./dataset/{object_id}/mobility.urdf"
        output_path = os.path.join(PREPROCESSED_PM_PATH, f"{object_id}/render")
        os.makedirs(output_path, exist_ok=True)
        
        result = render_part(
            scene=scene, 
            camera=camera,
            loader=loader,
            object_id=object_id,
            urdf_path=urdf_path,
            output_path=output_path,
            error_log_path=error_log_path
        )
        
        if result is not None:
            results.append(result)
            
            # Periodically dump results to save progress
            if len(results) % 10 == 0:
                with open(results_path, "w") as f:
                    json.dump(results, f, indent=4)

        break
    
    # Final save
    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)
    print("Processing Complete.")

if __name__ == "__main__":
    main()