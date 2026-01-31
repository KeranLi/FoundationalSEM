#!/usr/bin/env python
import os
import sys
import yaml
import torch
import argparse

from models.unet import UNet
from data.sem import SEMDataset, PretrainCollator
from utils.masking import BlockMaskGenerator
from engines.downstream import DownstreamEngine
from torch.utils.data import DataLoader

def main():
    parser = argparse.ArgumentParser(description='SEM Downstream Fine-tuning')
    parser.add_argument('--config', type=str, default='configs/pretrain_unet.yaml')
    parser.add_argument('--pretrained', type=str, required=True, help='path to pretrained model checkpoint')
    parser.add_argument('--task', type=str, default='segmentation', choices=['segmentation', 'classification'], 
                        help='downstream task type')
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 加载预训练模型
    model = UNet(config)
    
    # 加载预训练权重
    checkpoint = torch.load(args.pretrained, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded pretrained model from {args.pretrained}")
    
    # 提取编码器
    encoder = model.get_encoder()
    
    # 数据集 - 这里应该根据具体的下游任务调整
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
    
    # 微调引擎
    num_classes = 1  # 根据实际任务调整
    engine = DownstreamEngine(encoder, num_classes, train_loader, val_loader, config, device)
    
    engine.run()

if __name__ == '__main__':
    main()