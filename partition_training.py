from render_from_3dgs import scene
import os
from partition.cameras import Camera
from GS.surfel_gaussian.scene.gaussian_model import GaussianModel
from partition_for_scene import OptimizationParams
import torch
from Cameratools.dataloader import Dataloader
from GS.surfel_gaussian.gaussian_renderer import render
from models.render_for_init import device
import numpy as np
from PIL import Image
from GS.surfel_gaussian.utils.loss_utils import l1_loss, ssim, l2_loss
from torch.utils.tensorboard import SummaryWriter
import subprocess
import open3d as o3d
import torch.nn.functional as F

log_dir = "./logs"
os.makedirs(log_dir, exist_ok=True)
tb_process = subprocess.Popen([
    "tensorboard",
    f"--logdir={log_dir}",
    "--port=34281",
    "--host=0.0.0.0"  # 可选，本机和局域网可访问
],
stdout=subprocess.PIPE,
stderr=subprocess.PIPE
)

print("TensorBoard started on http://127.0.0.1:34282")

writer = SummaryWriter(log_dir=log_dir)

class PipelineParams():
    def __init__(self):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.depth_ratio = 0.0
        self.debug = False
        
def downsample(x, scale=0.5):
    return F.interpolate(
        x.unsqueeze(0),
        scale_factor=scale,
        mode='area'
    ).squeeze(0)

def main():
    img_folder = os.path.join("./data", scene, "images")
    output_folder = os.path.join("./outputs", scene)
    blocks_folder = os.path.join(output_folder, "blocks")
    cameras_folder = os.path.join(output_folder, "cameras")
    
    block_ids = []
    for name in os.listdir(blocks_folder):
        path = os.path.join(blocks_folder, name)
        if os.path.isdir(path) and name.startswith("block_"):
            idx = int(name.split("_")[1])
            block_ids.append(idx)
    print(f"find {len(block_ids)} blocks")
    
    pp = PipelineParams()
    background = [1, 1, 1]
    background = torch.tensor(background, dtype=torch.float32, device=device)
    
    for block in block_ids:
        if block == 0 or block ==1:
            continue
        block_folder = os.path.join(blocks_folder, f"block_{block}")
        names = []
        with open(os.path.join(block_folder, "cameras.txt"), 'r') as file:
            for line in file:
                line = line.strip()
                if line:
                    names.append(line)
        img_names = []
        img_exts = [".jpg", ".png", ".jpeg", ".bmp", ".tif", ".tiff"]
        cameras = []
        for name in names:
            for ext in img_exts:
                candidate = os.path.join(img_folder, name + ext)
                if os.path.exists(candidate):
                    img_names.append(candidate)
                    break
            camera_file = os.path.join(output_folder, "cameras", f"{name}.txt")
            cameras.append(Camera(camera_file))
        
        gaussians = GaussianModel(3)
        opt = OptimizationParams()
        params = torch.load(os.path.join(block_folder, "init.pth"), weights_only=False)
        gaussians.restore(params, opt)
        
        # get scene extent
        scene_points_path = os.path.join(block_folder, "init_points.ply")
        scene_pcd = o3d.io.read_point_cloud(scene_points_path)
        points = np.asarray(scene_pcd.points)
        center = points.mean(axis=0)
        distances = np.linalg.norm(points - center, axis=1)
        scene_extent = distances.max()
        
        # data preparation
        dataloader = Dataloader(img_names, cameras, patch_size=(640,640), train_ratio=0.8)
        train_data = None
        test_data = None
        max_train_data = 0
        whole_times = 0
        # training
        num_points = gaussians.get_xyz.shape[0]
        global_seen = torch.zeros(num_points, dtype=torch.bool, device='cuda')
        for iteration in range(opt.iterations):
            if not train_data:
                train_data = dataloader.get_train_data()
                max_train_data = len(train_data)
            img, camera = train_data.pop()
            h, w = img.shape[:2]
            ret = render(camera, gaussians, w, h, pp, background)
            rgb = ret["render"]
            index = ret["indexes"]
            distortion = ret["rend_dist"]
            viewspace_point_tensor, visibility_filter, radii = ret["viewspace_points"], ret["visibility_filter"], ret["radii"]
            
            if img.shape[-1] == 3:  # [H, W, 3]
                img = img.transpose(2, 0, 1)
            img = torch.from_numpy(img).float().to(rgb.device)
            rgb = downsample(rgb, opt.rgb_loss_scale)
            img = downsample(img, opt.rgb_loss_scale)
            Ll1 = l1_loss(rgb, img)
            Ll2 = l2_loss(rgb, img)
            Lssim = 1.0 - ssim(rgb, img)
            dist_loss = distortion.mean()
            loss = (Ll1 + Lssim + dist_loss)
            loss.backward()
            #gaussians.optimizer.step()
            #gaussians.optimizer.zero_grad()
            writer.add_scalar("Loss", loss.item(), iteration)
            
            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter) # accumulate grads
                
                if whole_times < opt.pruning_times: # accumulate seenability
                    valid_idx = index.view(-1)
                    valid_idx = valid_idx[valid_idx >= 0]
                    global_seen[valid_idx] = True
                else: # Densification and Pruning
                    if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                        size_threshold = 40
                        gaussians.densify_and_prune(opt.densify_grad_threshold * max_train_data, scene_extent, size_threshold)
                        global_seen = torch.zeros(gaussians.get_xyz.shape[0],
                                                  dtype=torch.bool,
                                                  device=global_seen.device
                                                  )
                
                if not train_data:
                    whole_times += 1
                    # 1,2: accumulate seenability and pruning gs
                    # 3,4: densification
                    # Pruning unseen gs
                    if whole_times == opt.pruning_times:
                        unseen_mask = ~global_seen
                        gaussians.prune_points(unseen_mask)
                        global_seen = torch.zeros(gaussians.get_xyz.shape[0],
                                                  dtype=torch.bool,
                                                  device=global_seen.device
                                                  )
                
                    if whole_times == opt.max_whole_time:
                        whole_times = 0
            
            if iteration % 200 == 0:
                image = Image.fromarray(rgb.permute(1, 2, 0).cpu().detach().numpy().astype(np.uint8))
                gt = Image.fromarray(img.permute(1, 2, 0).cpu().detach().numpy().astype(np.uint8))
                image.save(os.path.join(block_folder, "render.png"))
                gt.save(os.path.join(block_folder, "gt.png"))
        
        writer.close()

        tb_process.terminate()
        tb_process.wait()
        
        break
    
if __name__ == '__main__':
    main()