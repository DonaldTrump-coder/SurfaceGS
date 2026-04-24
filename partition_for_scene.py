import os
import open3d as o3d
from partition.block import Block, save_for_block
import math
from partition.cameras import Camera
import numpy as np
from Cameratools.Imgtools import downsample_for_intrinsic
from PIL import Image
from scipy.spatial import cKDTree
from render_from_3dgs import scene
from GS.surfel_gaussian.scene.gaussian_model import GaussianModel
import torch

pcd_num_per_block = 10000

class OptimizationParams():
    def __init__(self):
        self.iterations = 50_000
        self.position_lr_init = 0.000016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.feature_lr = 0.0025 * 0.01
        self.scaling_lr = 0.005 * 0.01
        self.rotation_lr = 0.001 * 0.01
        self.percent_dense = 0.00001
        self.lambda_dssim = 0.2
        self.lambda_dist = 0.0
        self.lambda_normal = 0.05

        self.densification_interval = 200
        self.densify_from_iter = 1000
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.002
        
        self.max_whole_time = 5 # the max time for a pruning-densification circle
        self.pruning_times = 4 # pruning
        
        self.rgb_loss_scale = 0.2

def main():
    pcd_path = os.path.join("./outputs", scene, "sparse.ply")
    output_folder = os.path.join("./outputs", scene)
    gt_depth_folder = os.path.join(output_folder, "gt_depths")
    
    factor_path = os.path.join(output_folder, "factor.txt")
    with open(factor_path, 'r') as file:
        content = file.read().strip()
        factor = float(content)
    
    images = []
    with open(os.path.join(output_folder, "names.txt"), 'r') as file:
        for line in file:
            stripped_line = line.strip()
            if stripped_line:
                images.append(stripped_line)
                
    cameras = []
    for name in images:
        camera_file = os.path.join(output_folder, "cameras", f"{name}.txt")
        cameras.append(Camera(camera_file))
        
    radiis = []
    for name in images:
        radii_file = os.path.join(output_folder, "radii", f"{name}.npy")
        radii = np.load(radii_file)
        radiis.append(radii) # [num_points]
    radiis = np.array(radiis) # [num_images, num_points]
        
    # get camera centers
    centers = []
    for camera in cameras:
        extrinsic = camera.extrinsic # [3, 4]
        R = extrinsic[:3, :3]
        t = extrinsic[:3, 3]
        center = -R.T @ t
        centers.append(center)
    centers = np.array(centers)
                
    # partition from point clouds
    pcd = o3d.io.read_point_cloud(pcd_path)
    num_points = len(pcd.points)
    bbox = pcd.get_axis_aligned_bounding_box()
    xyz = np.asarray(pcd.points)
    
    blocks = []
    expanded_blocks = []
    block_folder = os.path.join(output_folder, "blocks")
    os.makedirs(block_folder, exist_ok=True)
    
    x_length = bbox.max_bound[0] - bbox.min_bound[0]
    y_length = bbox.max_bound[1] - bbox.min_bound[1]
    total_area = x_length * y_length
    block_num = num_points / pcd_num_per_block # float
    block_area = total_area / block_num # float
    block_x = math.sqrt(block_area * (x_length / y_length))
    block_y = block_area / block_x
    num_blocks_x, num_blocks_y = math.ceil(x_length / block_x), math.ceil(y_length / block_y)
    block_x, block_y = x_length / num_blocks_x, y_length / num_blocks_y
    block_num = 0
    for i in range(num_blocks_x):
        for j in range(num_blocks_y):
            xmin = bbox.min_bound[0] + i * block_x
            ymin = bbox.min_bound[1] + j * block_y
            xmax = xmin + block_x
            ymax = ymin + block_y
            xmax = min(xmax, bbox.max_bound[0])
            ymax = min(ymax, bbox.max_bound[1])
            
            blocks.append(Block(xmin, ymin, xmax, ymax))
            
            expandedxmin = max(xmin - block_x, bbox.min_bound[0])
            expandedymin = max(ymin - block_y, bbox.min_bound[1])
            expandedxmax = min(xmax + block_x, bbox.max_bound[0])
            expandedymax = min(ymax + block_y, bbox.max_bound[1])
            expanded_block = Block(expandedxmin, expandedymin, expandedxmax, expandedymax)
            expanded_blocks.append(expanded_block)
            
            # assign cameras
            cameras_within = expanded_block.contains(centers)
            points = np.where((xyz[:, 0] >= xmin) & (xyz[:, 0] <= xmax) & 
                   (xyz[:, 1] >= ymin) & (xyz[:, 1] <= ymax))[0]
            if len(points) > 0:
                filtered_xyz = xyz[points]
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(filtered_xyz)
                block_fold = os.path.join(block_folder, f"block_{block_num}")
                os.makedirs(block_fold, exist_ok=True)
                o3d.io.write_point_cloud(os.path.join(block_fold, "init_points.ply"), pcd)
                
                radii_within = radiis[:, points]
                radiis_total = np.sum((radii_within / 3) ** 2 * np.pi, axis=1)
                cameras_within = cameras_within & (radiis_total > 10)
                assigned_cameras = np.array(images)[cameras_within] # names
            else:
                continue
            
            # 2dgs initialization
            scene_xyzs = np.empty((0, 3))
            scene_rgbs = np.empty((0, 3))
            scene_normals = np.empty((0, 3))
            scene_rotations = np.empty((0, 3, 3))
            for camera in assigned_cameras:
                gt_depth_path = os.path.join(gt_depth_folder, f"{camera}.npy")
                gt_depth = np.load(gt_depth_path)
                camera_file = os.path.join(output_folder, "cameras", f"{camera}.txt")
                img_file = os.path.join(output_folder, "downsampled_imgs", f"{camera}.jpg")
                rgb = np.array(Image.open(img_file))
                
                intrinsic = Camera(camera_file).intrinsic
                extrinsic = Camera(camera_file).extrinsic
                intrinsic = downsample_for_intrinsic(intrinsic, factor) # intrinsic and extrinsic for depth cameras
                fx, fy = intrinsic[0, 0], intrinsic[1, 1]
                cx, cy = intrinsic[0, 2], intrinsic[1, 2]
                R = extrinsic[:3, :3]
                t = extrinsic[:3, 3]
                
                # points3D
                height, width = gt_depth.shape
                u, v = np.meshgrid(np.arange(width), np.arange(height))
                d = gt_depth
                X_c = (u - cx) * d / fx
                Y_c = (v - cy) * d / fy
                Z_c = d
                points_camera = np.stack([X_c, Y_c, Z_c], axis=-1).reshape(-1, 3)
                points_3d = (R.T @ ((points_camera - t).T)).T # [num_points, 3]
                rgb_values = rgb[v, u]
                rgb_values = rgb_values.reshape(-1, 3)
                
                # normals
                dx = np.gradient(gt_depth, axis=1)
                dy = np.gradient(gt_depth, axis=0)
                normals_image = -np.stack([-dx, -dy, np.ones_like(dx)], axis=-1).reshape(-1, 3) # [num_points, 3]
                normals_3d = (R.T @ (normals_image.T)).T # [num_points, 3]
                
                # add
                if scene_xyzs.size > 0:
                    kdtree = cKDTree(scene_xyzs)
                    dist, _ = kdtree.query(points_3d, k=2)
                    mask = dist[:, 1] > 0.01
                    points_3d = points_3d[mask]
                    rgb_values = rgb_values[mask]
                    normals_3d = normals_3d[mask]
                scene_xyzs = np.vstack([scene_xyzs, points_3d])
                scene_rgbs = np.vstack([scene_rgbs, rgb_values])
                scene_normals = np.vstack([scene_normals, normals_3d])
            
            scene_normals = scene_normals / np.linalg.norm(scene_normals, axis=1, keepdims=True)
            tangent = np.tile(np.array([1, 0, 0]), (scene_normals.shape[0], 1))
            mask = np.abs(scene_normals[:, 0]) > 0.9
            tangent[mask] = np.array([0, 1, 0])
            u = np.cross(scene_normals, tangent)
            u = u / np.linalg.norm(u, axis=1, keepdims=True)
            v = np.cross(scene_normals, u)
            scene_rotations = np.stack([u, v, scene_normals], axis=-1)
            
            gs = GaussianModel(sh_degree=3)
            gs.create_from_pcd(xyz=scene_xyzs, rgb=scene_rgbs, rotations=scene_rotations, spatial_lr_scale=0.001)
            opt = OptimizationParams()
            gs.training_setup(opt)
            torch.save(gs.capture(), os.path.join(block_fold, "init.pth"))
            
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(scene_xyzs)
            pcd.colors = o3d.utility.Vector3dVector(scene_rgbs / 255.0)
            pcd.normals = o3d.utility.Vector3dVector(scene_normals)
            o3d.io.write_point_cloud(os.path.join(block_fold, "test.ply"), pcd)
            
            # save cameras
            cameras_file = os.path.join(block_fold, "cameras.txt")
            with open(cameras_file, 'w') as f:
                for name in assigned_cameras:
                    f.write(name + "\n")
            block_file = os.path.join(block_fold, "block.txt")
            expanded_block_file = os.path.join(block_fold, "expanded_block.txt")
            save_for_block(block_file, blocks[-1])
            save_for_block(expanded_block_file, expanded_blocks[-1])
            
            block_num += 1

if __name__ == "__main__":
    main()