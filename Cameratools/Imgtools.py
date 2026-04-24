import numpy as np
import cv2
import os
from PIL import Image

def downsample_for_intrinsic(K: np.ndarray, factor: float):
    """_summary_

    Args:
        K (np.ndarray): [[fx,0,cx],
                         [0,fy,cy],
                         [0,0,1]]
        factor (float): downsampling factor, >1
    """
    K_new = K.copy()
    K_new[:2, :] /= factor
    
    return K_new

def downsample_for_intrinsic_xy(K: np.ndarray, scale_x: float, scale_y: float):
    """
    Args:
        K (np.ndarray): [[fx,0,cx],
                         [0,fy,cy],
                         [0,0,1]]
        scale_x (float): width downsample factor (>1)
        scale_y (float): height downsample factor (>1)
    """
    K_new = K.copy().astype(float)

    K_new[0, 0] /= scale_x
    K_new[0, 2] /= scale_x

    K_new[1, 1] /= scale_y
    K_new[1, 2] /= scale_y

    return K_new

def downsample_for_img(img: np.ndarray, # (H,W,C)
                       factor: float # downsampling factor, >1
                       ):
    h, w, _ = img.shape
    new_h = int(h / factor)
    new_w = int(w / factor)
    
    img = cv2.resize(
        img,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )
    
    return img

def get_factor(images_folder, target_height):
    valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
    image_files = sorted([
        f for f in os.listdir(images_folder)
        if f.lower().endswith(valid_exts)
    ])
    image_path = os.path.join(images_folder, image_files[0])
    with Image.open(image_path) as img:
        _, height = img.size
        
    factor = height / target_height
    return max(factor, 1.0) # factor > 1