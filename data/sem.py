import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
from .mask_generator import BlockMaskGenerator

class SEMDataset(Dataset):
    def __init__(self, img_dir, config, is_train=True):
        self.img_dir = img_dir
        self.config = config
        self.is_train = is_train
        
        # 支持的格式
        self.extensions = ['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp']
        self.images = self._load_image_list()
        
        # 变换
        self.transform = self._build_transforms()
        
        # 掩码生成器
        mask_cfg = config['masking']
        self.mask_gen = BlockMaskGenerator(
            input_size=config['data']['img_size'],
            mask_ratio=mask_cfg['ratio'],
            block_size=mask_cfg['block_size']
        )
    
    def _load_image_list(self):
        images = []
        for root, _, files in os.walk(self.img_dir):
            for f in files:
                if any(f.lower().endswith(ext) for ext in self.extensions):
                    images.append(os.path.join(root, f))
        return images
    
    def _build_transforms(self):
        img_size = self.config['data']['img_size']
        mean = self.config['data']['mean']
        std = self.config['data']['std']
        
        if self.is_train:
            return T.Compose([
                T.Resize((img_size, img_size)),
                T.RandomHorizontalFlip(0.5),
                T.RandomRotation(90),  # SEM矿物通常旋转不变
                T.ToTensor(),
                T.Normalize(mean, std)
            ])
        else:
            return T.Compose([
                T.Resize((img_size, img_size)),
                T.ToTensor(),
                T.Normalize(mean, std)
            ])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        
        # 加载灰度图
        image = Image.open(img_path).convert('L')
        image = self.transform(image)
        
        return {
            'image': image,
            'path': img_path
        }

class PretrainCollator:
    """批处理掩码生成（提高效率）"""
    def __init__(self, mask_generator):
        self.mask_generator = mask_generator
    
    def __call__(self, batch):
        images = torch.stack([item['image'] for item in batch])
        paths = [item['path'] for item in batch]
        
        # 批量生成掩码
        masks = self.mask_generator(len(batch))
        
        # 应用掩码
        masked_images = images * (1 - masks)
        
        return {
            'input': masked_images,
            'target': images,
            'mask': masks,
            'path': paths
        }