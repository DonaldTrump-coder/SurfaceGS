from partition.cameras import Camera
from PIL import Image
import numpy as np
from Cameratools.Imgtools import downsample_for_intrinsic_xy
import random

class Dataloader():
    def __init__(self,
                 image_paths: list[str],
                 cameras: list[Camera],
                 patch_size = (512, 512), # (height, width):
                 train_ratio = 0.8, # ratio of training set
                ):
        data_list = []
        for idx, img in enumerate(image_paths):
            camera = cameras[idx]
            img = Image.open(img).convert("RGB")
            w, h = img.size
            patch_h, patch_w = patch_size
            new_w = max((w // patch_w) * patch_w, patch_w)
            new_h = max((h // patch_h) * patch_h, patch_h)
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            camera.intrinsic = downsample_for_intrinsic_xy(camera.intrinsic, w/new_w, h/new_h)
            img = np.array(img)
            for y in range(0, new_h, patch_h):
                for x in range(0, new_w, patch_w):
                    patch = img[y:y+patch_h, x:x+patch_w, :]
                    extrinsic = camera.extrinsic
                    intrinsic = camera.intrinsic.copy()
                    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
                    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
                    cx = cx - x
                    cy = cy - y
                    intrinsic = np.array([[fx, 0, cx],
                                        [0, fy, cy],
                                        [0, 0, 1]]
                                        )
                    new_camera = Camera(None)
                    new_camera.intrinsic = intrinsic
                    new_camera.extrinsic = extrinsic
                    data_list.append((patch, new_camera))
                    
        random.shuffle(data_list)
        split_idx = int(len(data_list) * train_ratio)
        self.train_data = data_list[:split_idx]
        self.test_data = data_list[split_idx:]
        
    def get_train_data(self):
        data = self.train_data.copy()
        random.shuffle(data)
        return data
    
    def get_test_data(self):
        return self.test_data.copy()