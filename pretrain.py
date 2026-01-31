#!/usr/bin/env python
import os
import sys
import yaml
import torch
import argparse

from models.unet import UNet
from data.sem import SEMDataset, PretrainCollator
from utils.masking import BlockMaskGenerator
from engines.pretrain import PretrainEngine
from torch.utils.data import DataLoader

def main():
    parser = argparse.ArgumentParser(description='SEM Self-Supervised Pre-training')
    parser.add_argument('--config', type=str, default='configs/pretrain_unet.yaml')
    parser.add_argument('--resume', type=str, default=None, help='resume from checkpoint')
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # 创建输出目录
    os.makedirs(config['project']['output_dir'], exist_ok=True)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 数据集
    train_dataset = SEMDataset(config['data']['train_dir'], config, is_train=True)
    val_dataset = SEMDataset(config['data']['val_dir'], config, is_train=False)
    
    mask_gen = BlockMaskGenerator(
        input_size=config['data']['img_size'],
        mask_ratio=config['masking']['ratio'],
        block_size=config['masking']['block_size']
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers'],
        collate_fn=PretrainCollator(mask_gen),
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers'],
        collate_fn=PretrainCollator(mask_gen)
    )
    
    # 模型
    model = UNet(config)
    print(f"Model params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    
    # 训练引擎
    engine = PretrainEngine(model, train_loader, val_loader, config, device)
    
    if args.resume:
        # 如果有保存的检查点，则加载
        checkpoint = torch.load(args.resume, map_location=device)
        engine.model.load_state_dict(checkpoint['model_state_dict'])
        engine.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        engine.epoch = checkpoint['epoch']
        engine.best_loss = checkpoint['best_loss']
    
    engine.run()

if __name__ == '__main__':
    main()