import urdfpy
from urdfpy import URDF
import os
import xml.etree.ElementTree as ET
from io import BytesIO
import tqdm
import concurrent.futures

def load_partnet_urdf(sample_path: str):
    """
    Loads a non-compliant PartNet-Mobility URDF file by patching XML errors in memory.
    """
    abs_path = os.path.abspath(sample_path)
    base_dir = os.path.dirname(abs_path)
    
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"URDF file not found: {abs_path}")

    tree = ET.parse(abs_path)
    root = tree.getroot()
    
    for joint in root.findall("joint"):
        limit = joint.find("limit")
        if limit is not None:
            if "velocity" not in limit.attrib:
                limit.set("velocity", "100.0")
            if "effort" not in limit.attrib:
                limit.set("effort", "100.0")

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
    # Fix for urdfpy path resolution
    xml_buffer.name = abs_path
    
    return URDF.load(xml_buffer)

def create_tree(sample_path: str):
    urdf_object = load_partnet_urdf(sample_path)
    
    tree = {}
    for joint in urdf_object.joints:
        if joint.parent in tree:
            tree[joint.parent].append(joint)
        else:
            tree[joint.parent] = [joint]
    return tree

def DFS(tree, u: str, par: str, depth: int = 0) -> int:
    returned_depth = depth
    for v in tree.get(u, []):
        if v.child == par: continue
        
    return returned_depth

def main():
    sample_path: str = "dataset/3398/mobility.urdf"
    create_tree(sample_path)

if __name__ == "__main__":
    main()