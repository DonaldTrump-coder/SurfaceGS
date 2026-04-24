import numpy as np

class Camera:
    def __init__(self, camera_file = None):
        self.intrinsic = np.zeros((3, 3))
        self.extrinsic = np.zeros((3, 4))
        
        if camera_file is None:
            return
        
        with open(camera_file, 'r') as file:
            for i in range(3):
                line = file.readline().strip()
                self.intrinsic[i] = list(map(float, line.split()))
            
            for i in range(3):
                while True:
                    line = file.readline().strip()
                    if line:
                        self.extrinsic[i] = list(map(float, line.split()))
                        break