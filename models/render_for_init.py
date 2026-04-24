from GS.gaussian_splatting.scene.gaussian_model import GaussianModel
from Cameratools.Colmap import read_cameras_binary, read_images_binary, read_points3d_binary, get_camera_intrinsics
import numpy as np
from GS.gaussian_splatting.utils.graphics_utils import BasicPointCloud
from GS.gaussian_splatting.scene.cameras import MiniCam
from GS.gaussian_splatting.gaussian_renderer import render
import torch
from Cameratools.Imgtools import downsample_for_intrinsic

zfar = 1000
znear = 0.001
device = "cuda"

def render_for_init(pcd_file, cameras_file, images_file, downsmaple_factor):
    # Load point cloud
    points3D = read_points3d_binary(pcd_file)
    cameras = read_cameras_binary(cameras_file)
    images = read_images_binary(images_file)
    
    xyz = np.array([point.xyz for point in points3D.values()])
    rgb = np.array([point.rgb / 255.0 for point in points3D.values()])
    
    # Load camera parameters
    extrinsics = []
    intrinsics = []
    widths = []
    heights = []
    names = []
    for _, image in images.items():
        camera = cameras[image.camera_id]
        width = int(cameras[image.camera_id].width / downsmaple_factor)
        height = int(cameras[image.camera_id].height / downsmaple_factor)
        name = image.name
        K = downsample_for_intrinsic(get_camera_intrinsics(camera), downsmaple_factor)
        R = image.qvec2rotmat()
        t = image.tvec
        R = R.T
        extrinsic = np.zeros([3, 4])
        extrinsic[:3, :3] = R
        extrinsic[:3, 3] = t
        extrinsics.append(extrinsic)
        intrinsics.append(K)
        widths.append(width)
        heights.append(height)
        names.append(name)
        
    # Render GS
    gs3d_model = GaussianModel(1, "default")
    pcd = BasicPointCloud(xyz, rgb, None)
    gs3d_model.create_from_pcd(pcd=pcd, cam_infos=len(extrinsics), spatial_lr_scale=1.0)
    pp = PipelineParams()
    background = [1, 1, 1]
    background = torch.tensor(background, dtype=torch.float32, device=device)
    depths = []
    radii = []
    imgs = []
    for i in range(len(extrinsics)):
        K = intrinsics[i]
        fx = K[0, 0]
        fy = K[1, 1]
        fovx = 2 * np.arctan(widths[i] / (2 * fx))
        fovy = 2 * np.arctan(heights[i] / (2 * fy))
        camera = MiniCam(width=widths[i],
                         height=heights[i],
                         fovy=fovy,
                         fovx=fovx,
                         znear=znear,
                         zfar=zfar,
                         extrinsic=extrinsics[i],
                         data_device=device
                         )
        output = render(camera, gs3d_model, pp, background)
        imgs.append(output["render"])
        depths.append(output["depth"])
        radii.append(output["radii"])
    
    return names, imgs, depths, radii, extrinsics, intrinsics, xyz
        
class PipelineParams():
    def __init__(self):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        self.antialiasing = False