import numpy as np
import open3d as o3d
import os

def save_ply(save_path, xyz):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    o3d.io.write_point_cloud(save_path, pcd)
    
def save_radii(radii, path):
    np.save(path, radii)
    
def save_camera(path, intrinsic, extrinsic):
    R = extrinsic[:3, :3]
    R = R.T # world to camera
    extrinsic[:3, :3] = R
    
    with open(path, 'w') as f:
        np.savetxt(f, intrinsic, fmt="%.6f")
        f.write("\n\n")
        np.savetxt(f, extrinsic, fmt="%.6f")
        
def save_name(path, names):
    with open(path, 'w') as f:
        for name in names:
            name = os.path.splitext(name)[0]
            f.write(name + '\n')