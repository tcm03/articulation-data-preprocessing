import urdfpy
import urdfpy.utils
from urdfpy import URDF
import os
import shutil
import numpy as np
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as R
from io import BytesIO
import trimesh
import json

_original_load_meshes = urdfpy.utils.load_meshes

def safe_load_meshes(filename, **kwargs):
    try:
        meshes = _original_load_meshes(filename, **kwargs)
        if not meshes:
            raise ValueError("Empty mesh found")
        return meshes
    except Exception:
        # Return a tiny dummy box if mesh loading fails so URDF loading doesn't crash
        return [trimesh.creation.box(extents=(0.001, 0.001, 0.001))]

urdfpy.utils.load_meshes = safe_load_meshes

def matrix_to_xyz_rpy(matrix):
    """Converts a 4x4 transformation matrix to XYZ and RPY (roll-pitch-yaw)."""
    xyz = matrix[:3, 3]
    r = R.from_matrix(matrix[:3, :3])
    rpy = r.as_euler('xyz')
    return xyz, rpy

def copy_mesh_assets(src_obj_path, output_root):
    """
    Copies .obj and .mtl files to the 'textured_objs' subdirectory in output_root.
    """
    if not os.path.exists(src_obj_path):
        return

    # Define destination folder: output_root/textured_objs
    dest_folder = os.path.join(output_root, "textured_objs")
    os.makedirs(dest_folder, exist_ok=True)

    # 1. Copy the OBJ file
    obj_name = os.path.basename(src_obj_path)
    dest_obj_path = os.path.join(dest_folder, obj_name)
    
    if not os.path.exists(dest_obj_path):
        shutil.copy2(src_obj_path, dest_obj_path)

    # 2. Parse OBJ to find .mtl files and copy them
    src_dir = os.path.dirname(src_obj_path)
    mtl_filenames = []
    
    try:
        with open(src_obj_path, 'r', errors='ignore') as f:
            for line in f:
                if line.strip().startswith('mtllib'):
                    # Format: mtllib filename.mtl
                    parts = line.split()
                    if len(parts) > 1:
                        mtl_filenames.append(parts[1])
    except Exception as e:
        print(f"Warning parsing OBJ {obj_name}: {e}")

    for mtl_name in mtl_filenames:
        src_mtl = os.path.join(src_dir, mtl_name)
        dest_mtl = os.path.join(dest_folder, mtl_name)
        
        if os.path.exists(src_mtl) and not os.path.exists(dest_mtl):
            shutil.copy2(src_mtl, dest_mtl)

def load_partnet_urdf(sample_path: str):
    """
    Loads non-compliant PartNet-Mobility URDFs by patching XML errors in memory.
    """
    abs_path = os.path.abspath(sample_path)
    base_dir = os.path.dirname(abs_path)
    
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"URDF file not found: {abs_path}")

    tree = ET.parse(abs_path)
    root = tree.getroot()
    
    # Patch missing limit attributes
    for joint in root.findall("joint"):
        limit = joint.find("limit")
        if limit is not None:
            if "velocity" not in limit.attrib:
                limit.set("velocity", "100.0")
            if "effort" not in limit.attrib:
                limit.set("effort", "100.0")

    # Resolve relative paths to absolute paths
    for link in root.findall("link"):
        for element in link:
            if element.tag in ["visual", "collision"]:
                geometry = element.find("geometry")
                if geometry is not None:
                    mesh = geometry.find("mesh")
                    if mesh is not None and "filename" in mesh.attrib:
                        filename = mesh.attrib["filename"]
                        if not os.path.isabs(filename):
                            abs_filename = os.path.abspath(os.path.join(base_dir, filename))
                            mesh.set("filename", abs_filename)

    xml_buffer = BytesIO()
    tree.write(xml_buffer)
    xml_buffer.seek(0)
    xml_buffer.name = abs_path
    return URDF.load(xml_buffer)

def flatten_urdf(urdf_object):
    """
    Re-parents all links to 'base', updating their joint origins 
    to their global pose.
    """
    fk = urdf_object.link_fk(cfg=None)
    
    if not urdf_object.links:
        return urdf_object
        
    base_link = urdf_object.links[0]
    base_tf_inv = np.linalg.inv(fk[base_link])

    for joint in urdf_object.joints:
        child_link = urdf_object.link_map[joint.child]
        
        if child_link == base_link:
            continue

        global_tf = fk[child_link]
        rel_tf = np.dot(base_tf_inv, global_tf)
        
        # Update Joint Data
        joint.parent = base_link.name
        
        # Update Origin
        xyz, rpy = matrix_to_xyz_rpy(rel_tf)
        joint.origin = np.eye(4)
        joint.origin[:3, 3] = xyz
        joint.origin[:3, :3] = R.from_euler('xyz', rpy).as_matrix()

    return urdf_object

def save_urdf_custom(urdf_object, output_path, original_urdf_path):
    """
    Saves the flattened URDF and copies assets to match the structure:
      output_folder/
        mobility_flat.urdf
        textured_objs/  <-- .obj and .mtl
        images/         <-- .png textures
    """
    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)

    source_root = os.path.dirname(os.path.abspath(original_urdf_path))
    src_images_dir = os.path.join(source_root, "images")
    dest_images_dir = os.path.join(output_dir, "images")
    if os.path.exists(src_images_dir):
        if os.path.exists(dest_images_dir):
            shutil.rmtree(dest_images_dir)
        shutil.copytree(src_images_dir, dest_images_dir)
        print(f"Copied images folder to: {dest_images_dir}")
    else:
        print("Warning: No 'images' folder found in source directory.")
    
    root = ET.Element("robot", name=urdf_object.name)
    
    def vec2str(vec):
        return " ".join([f"{v:.6f}" for v in vec])

    # Write Links
    for link in urdf_object.links:
        link_elem = ET.SubElement(root, "link", name=link.name)
        
        def process_geom(obj_list, tag_name):
            for obj in obj_list:
                elem = ET.SubElement(link_elem, tag_name)
                if obj.origin is not None:
                    xyz, rpy = matrix_to_xyz_rpy(obj.origin)
                    ET.SubElement(elem, "origin", xyz=vec2str(xyz), rpy=vec2str(rpy))
                
                geo_elem = ET.SubElement(elem, "geometry")
                if obj.geometry.mesh is not None:
                    mesh = obj.geometry.mesh
                    mesh_elem = ET.SubElement(geo_elem, "mesh")
                    
                    # Retrieve original filename
                    original_path = None
                    if hasattr(mesh, 'metadata') and mesh.metadata.get('file_path'):
                        original_path = mesh.metadata['file_path']
                    elif hasattr(obj.geometry.mesh, 'filename'): 
                         original_path = obj.geometry.mesh.filename
                    else:
                         original_path = getattr(obj.geometry.mesh, 'filename', None)

                    if original_path and os.path.exists(original_path):
                        # 1. Copy .obj and .mtl to 'textured_objs' folder
                        copy_mesh_assets(original_path, output_dir)
                        
                        # 2. Update XML to point to "textured_objs/filename.obj"
                        mesh_name = os.path.basename(original_path)
                        # PartNet convention: store meshes in 'textured_objs/'
                        relative_mesh_path = os.path.join("textured_objs", mesh_name)
                        mesh_elem.set("filename", relative_mesh_path)
                        
                        if obj.geometry.mesh.scale is not None:
                            s = obj.geometry.mesh.scale
                            if isinstance(s, (float, int)): s = [s, s, s]
                            mesh_elem.set("scale", vec2str(s))
        
        process_geom(link.visuals, "visual")
        process_geom(link.collisions, "collision")

        # Write Inertial (with fix for ROS)
        if link.inertial:
            inertial = link.inertial
            in_elem = ET.SubElement(link_elem, "inertial")
            
            ET.SubElement(in_elem, "mass", value=str(inertial.mass))
            
            if inertial.origin is not None:
                 xyz, rpy = matrix_to_xyz_rpy(inertial.origin)
                 ET.SubElement(in_elem, "origin", xyz=vec2str(xyz), rpy=vec2str(rpy))
            
            if inertial.inertia is not None:
                inertia = inertial.inertia
                ET.SubElement(in_elem, "inertia", 
                    ixx=str(inertia[0,0]), ixy=str(inertia[0,1]), ixz=str(inertia[0,2]),
                    iyy=str(inertia[1,1]), iyz=str(inertia[1,2]), izz=str(inertia[2,2]))
            else:
                # Inject dummy inertia to prevent ROS crashes
                ET.SubElement(in_elem, "inertia", 
                    ixx="0.001", ixy="0.0", ixz="0.0",
                    iyy="0.001", iyz="0.0", izz="0.001")

    # Write Joints
    for joint in urdf_object.joints:
        joint_elem = ET.SubElement(root, "joint", name=joint.name, type=joint.joint_type)
        ET.SubElement(joint_elem, "parent", link=joint.parent)
        ET.SubElement(joint_elem, "child", link=joint.child)
        
        xyz, rpy = matrix_to_xyz_rpy(joint.origin)
        ET.SubElement(joint_elem, "origin", xyz=vec2str(xyz), rpy=vec2str(rpy))
        
        if joint.axis is not None:
            ET.SubElement(joint_elem, "axis", xyz=vec2str(joint.axis))
        
        if joint.limit is not None:
            limit_attr = {
                "lower": str(joint.limit.lower),
                "upper": str(joint.limit.upper),
                "effort": str(joint.limit.effort),
                "velocity": str(joint.limit.velocity)
            }
            ET.SubElement(joint_elem, "limit", **limit_attr)

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ", level=0)
    tree.write(output_path, encoding="utf-8", xml_declaration=True)
    print(f"Successfully saved flattened URDF to: {output_path}")

def get_object_json(urdf_object, output_path):
    """
    Saves joint information to a JSON file.
    Calculates the global axis by applying the joint's rotation (RPY) to its local axis.
    """
    saved_json = {}

    for joint in urdf_object.joints:
        if joint.joint_type == "fixed":
            continue
        rotation_matrix = joint.origin[:3, :3]
        # Global Axis = RotationMatrix * LocalAxis
        if joint.axis is not None:
            # joint.axis is usually a (3,) numpy array
            global_axis = rotation_matrix @ joint.axis
            global_axis = global_axis.tolist()
        else:
            # Fixed joints or joints without axis (default to z-axis or zero)
            global_axis = [0.0, 0.0, 0.0]

        # 3. Get Limits safely
        lower = 0.0
        upper = 0.0
        if joint.limit is not None:
            lower = joint.limit.lower
            upper = joint.limit.upper

        # 4. Populate Dictionary
        saved_json[joint.name] = {
            "type": joint.joint_type,
            # Extract just the XYZ translation from the 4x4 matrix
            "origin": joint.origin[:3, 3].tolist(),
            "axis": global_axis,
            "motion_lower": lower,
            "motion_upper": upper
        }

    # Ensure output directory exists
    output_dir = os.path.dirname(os.path.abspath(output_path))
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Save to file
    with open(output_path, 'w') as f:
        json.dump(saved_json, f, indent=4)
    
    return saved_json

def main():
    # Input Path
    sample_path = "dataset/44826/mobility.urdf"
    
    # Output Path
    # The script will create 'textured_objs' and 'images' folders INSIDE this 'modified_urdf' folder.
    output_path = "dataset/44826/modified_urdf/mobility_flat.urdf"

    print(f"Processing: {sample_path}")
    
    # 1. Load
    urdf = load_partnet_urdf(sample_path)
    print(f"Loaded {urdf.name} with {len(urdf.links)} links.")

    # 2. Flatten
    urdf = flatten_urdf(urdf)
    print("URDF flattened (Depth 1).")

    # 3. Save
    # We pass 'sample_path' to help locate the 'images' folder
    save_urdf_custom(urdf, output_path, sample_path)
    
    json_output_path = "dataset/44826/modified_urdf/mobility.json"
    result = get_object_json(urdf, json_output_path)
    print(result)

if __name__ == "__main__":
    main()