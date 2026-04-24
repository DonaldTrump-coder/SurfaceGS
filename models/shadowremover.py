import torch
import numpy as np
import cv2
#from models.SpA_Former.SpA_Former import Generator
from models.SpA_Former.SpA_Former import Generator

class ShadowRemover:
    def __init__(self, model_path, width, height, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = Generator(gpu_ids=[0])
        state_dict = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        
        self.width = width
        self.height = height
    
    def __call__(self, img: np.ndarray):
        assert img.ndim == 3 and img.shape[2] == 3, "Must input HWC 3"
        if img.dtype == np.uint8:
            x = img.astype(np.float32) / 255.0
        else:
            x = img.astype(np.float32)
        h0, w0 = img.shape[:2]
        
        x = cv2.resize(x, (self.width, self.height))
        x = np.transpose(x, (2, 0, 1))
        x = torch.from_numpy(x).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, out = self.model(x)
        out_ = out.cpu().numpy()[0]
        out_rgb = np.clip(out_[:3], 0, 1)
        out_rgb = out_rgb.transpose(1, 2, 0)
        out_rgb = cv2.resize(out_rgb, (w0, h0))
        final_img = (out_rgb * 255).astype(np.uint8)
        return final_img