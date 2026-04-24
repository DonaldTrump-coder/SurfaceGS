import os
from models.render_for_init import render_for_init
from Cameratools.Imgtools import get_factor
from filetools.save_imgs import replace_extension, save_rgb, save_depth
from filetools.save_pcd import save_ply, save_radii, save_name, save_camera
from Cameratools.Imgtools import downsample_for_intrinsic, downsample_for_img
from PIL import Image
import numpy as np
from models.shadowremover import ShadowRemover

scene = "UAVdataset"
downsample_target_h = 400
shadow_remover_path = "./models/SpA_Former/weights/gen_model_epoch_160.pth"

def main():
    data_folder = os.path.join("./data", scene)
    images_folder = os.path.join(data_folder, "images")
    sparse_folder = os.path.join(data_folder, "sparse", "0")
    pcd_file = os.path.join(sparse_folder, "points3D.bin")
    cameras_file = os.path.join(sparse_folder, "cameras.bin")
    images_file = os.path.join(sparse_folder, "images.bin")
    
    output_folder = os.path.join("outputs", scene)
    os.makedirs(output_folder, exist_ok=True)
    
    downsampled_img_folder = os.path.join(output_folder, "downsampled_imgs")
    os.makedirs(downsampled_img_folder, exist_ok=True)
    
    factor = get_factor(images_folder, downsample_target_h)

    names, imgs, depths, radii, extrinsics, intrinsics, xyz = render_for_init(pcd_file, cameras_file, images_file, factor)
    
    # saving
    rgb_folder = os.path.join(output_folder, "rgbs")
    os.makedirs(rgb_folder, exist_ok=True)
    depth_folder = os.path.join(output_folder, "depths")
    os.makedirs(depth_folder, exist_ok=True)
    radii_folder = os.path.join(output_folder, "radii")
    os.makedirs(radii_folder, exist_ok=True)
    pcd_file = os.path.join(output_folder, "sparse.ply")
    name_file = os.path.join(output_folder, "names.txt")
    camera_folder = os.path.join(output_folder, "cameras")
    os.makedirs(camera_folder, exist_ok=True)
    
    for i, name in enumerate(names):
        rgb_name = replace_extension(name, '.jpg')
        path = os.path.join(rgb_folder, rgb_name)
        save_rgb(imgs[i].detach().cpu().numpy(), path)
        
        npy_name = replace_extension(name, '.npy')
        png_name = replace_extension(name, '.png')
        npy_path = os.path.join(depth_folder, npy_name)
        png_path = os.path.join(depth_folder, png_name)
        save_depth(depths[i].detach().cpu().numpy(), npy_path, png_path)
        
        radii_name = replace_extension(name, '.npy')
        path = os.path.join(radii_folder, radii_name)
        save_radii(radii[i].detach().cpu().numpy(), path)
        
        camera_name = replace_extension(name, '.txt')
        path = os.path.join(camera_folder, camera_name)
        save_camera(path, downsample_for_intrinsic(intrinsics[i], 1 / factor), extrinsics[i])
        
        original_img_path = os.path.join(images_folder, name)
        img = np.array(Image.open(original_img_path))
        img = downsample_for_img(img, factor)
        downsampled_name = replace_extension(name, '.jpg')
        downsampled_path = os.path.join(downsampled_img_folder, downsampled_name)
        img = Image.fromarray(img).save(downsampled_path)
    
    save_ply(pcd_file, xyz)
    save_name(name_file, names)
    
    factor_file = os.path.join(output_folder, "factor.txt")
    with open(factor_file, 'w') as f:
        f.write(str(factor))
        
    # estimate depth for downsampled imgs
    shadowremover = ShadowRemover(shadow_remover_path, 480, 640)
    for name in names:
        rgb_name = replace_extension(name, '.jpg')
        npy_name = replace_extension(name, '.npy')
        rendered_path = os.path.join(rgb_folder, rgb_name)
        downsampled_path = os.path.join(downsampled_img_folder, downsampled_name)
        depth_path = os.path.join(depth_folder, npy_name)
        
        # remove for shadows
        downsampled_img = Image.open(downsampled_path).convert('RGB')
        downsampled_img = np.array(downsampled_img)[..., ::-1]
        shadow_free_downsampled_img = shadowremover(downsampled_img)
        shadow_free_rgb = shadow_free_downsampled_img[..., ::-1]
        
        # estimating depths
    
if __name__ == "__main__":
    main()