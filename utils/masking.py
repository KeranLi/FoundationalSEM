import torch
import numpy as np
import random

class MaskGenerator:
    """自监督掩码生成器基类"""
    def __init__(self, input_size=256):
        self.input_size = input_size
    
    def __call__(self, batch_size):
        raise NotImplementedError

class BlockMaskGenerator(MaskGenerator):
    """块级掩码"""
    def __init__(self, input_size=256, mask_ratio=0.75, block_size=16, 
                 min_aspect=0.3, max_aspect=3.0):
        super().__init__(input_size)
        self.mask_ratio = mask_ratio
        self.block_size = block_size
        self.min_aspect = min_aspect
        self.max_aspect = max_aspect
        
        self.num_blocks = (input_size // block_size) ** 2
        self.num_mask_blocks = int(self.num_blocks * mask_ratio)
    
    def __call__(self, batch_size):
        h = w = self.input_size // self.block_size
        masks = []
        
        for _ in range(batch_size):
            # 创建块级掩码图
            mask = torch.zeros(h, w)
            
            # 随机选择块（可改进为连续块以模拟矿物区域）
            num_keep = self.num_blocks - self.num_mask_blocks
            indices = torch.randperm(self.num_blocks)[:num_keep]
            mask.view(-1)[indices] = 1
            
            # 上采样到像素级
            mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, h, w]
            mask = torch.nn.functional.interpolate(
                mask, size=(self.input_size, self.input_size), mode='nearest'
            )
            masks.append(mask.squeeze())
        
        return torch.stack(masks).unsqueeze(1)  # [B, 1, H, W]

class RandomMaskGenerator(MaskGenerator):
    """随机像素掩码"""
    def __init__(self, input_size=256, mask_ratio=0.75):
        super().__init__(input_size)
        self.mask_ratio = mask_ratio
    
    def __call__(self, batch_size):
        masks = torch.rand(batch_size, 1, self.input_size, self.input_size)
        return (masks > self.mask_ratio).float()

class GridMaskGenerator(MaskGenerator):
    """网格掩码"""
    def __init__(self, input_size=256, grid_size=32, mask_ratio=0.75):
        super().__init__(input_size)
        self.grid_size = grid_size
        self.num_grids = (input_size // grid_size) ** 2
        self.num_keep = int(self.num_grids * (1 - mask_ratio))
    
    def __call__(self, batch_size):
        h = w = self.input_size // self.grid_size
        masks = []
        
        for _ in range(batch_size):
            mask = torch.zeros(h, w)
            indices = torch.randperm(self.num_grids)[:self.num_keep]
            mask.view(-1)[indices] = 1
            mask = mask.repeat_interleave(self.grid_size, 0).repeat_interleave(self.grid_size, 1)
            masks.append(mask.unsqueeze(0))
        
        return torch.stack(masks)