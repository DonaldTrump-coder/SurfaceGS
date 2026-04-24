import numpy as np
from PIL import Image
import os
from models.render_for_init import zfar

def replace_extension(filename, new_extension):
    base_name, _ = os.path.splitext(filename)
    return base_name + new_extension

def save_rgb(rgbs, save_path):
    if rgbs.ndim == 3 and rgbs.shape[0] == 3:
        rgbs = np.transpose(rgbs, (1, 2, 0))
    if rgbs.dtype != np.uint8:
        rgbs = (rgbs * 255).astype(np.uint8)
    img = Image.fromarray(rgbs)
    img.save(save_path)
    
def save_depth(depth_map, save_path_npy, save_path_png):
    depth_map[np.isclose(depth_map, 0)] = zfar
    depth_map = 1 / depth_map # inv_depth -> depth
    if depth_map.ndim == 3 and depth_map.shape[0] == 1:
        depth_map = depth_map.squeeze(axis=0)
    np.save(save_path_npy, depth_map)
    depth_normalized = np.clip(depth_map, 0, np.max(depth_map))
    depth_normalized = ((depth_normalized - np.min(depth_normalized)) / (np.max(depth_normalized) - np.min(depth_normalized)) * 255).astype(np.uint8)
    img = Image.fromarray(depth_normalized)
    img.save(save_path_png)