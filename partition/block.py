from dataclasses import dataclass

@dataclass
class Block:
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    
    def contains(self, centerarray):
        x, y = centerarray[:, 0], centerarray[:, 1]
        return (self.x_min <= x) & (x <= self.x_max) & (self.y_min <= y) & (y <= self.y_max)
    
def save_for_block(file_path, block: Block):
    with open(file_path, 'w') as f:
        f.write(f"xmin: {block.x_min}\n")
        f.write(f"ymin: {block.y_min}\n")
        f.write(f"xmax: {block.x_max}\n")
        f.write(f"ymax: {block.y_max}\n")