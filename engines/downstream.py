import torch
import torch.nn as nn

class SegmentationHead(nn.Module):
    """轻量级分割头"""
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(128, num_classes, 1)
        )
    
    def forward(self, x):
        return self.head(x)

class DownstreamEngine:
    def __init__(self, encoder, num_classes, dataloader, val_loader, config, device):
        # 构建分割模型：预训练编码器 + 新分割头
        self.encoder = encoder
        self.seg_head = SegmentationHead(encoder.channels[-1], num_classes)  # 使用编码器最后一层通道数
        
        # 合并参数
        all_params = list(self.seg_head.parameters())
        if not config.get('freeze_encoder', False):
            all_params.extend(self.encoder.parameters())
        
        # 优化器
        self.optimizer = torch.optim.AdamW(
            all_params,
            lr=config['training']['lr'],
            weight_decay=config['training']['weight_decay']
        )
        
        # 设备
        self.seg_head = self.seg_head.to(device)
        self.encoder = self.encoder.to(device)
        self.device = device
        self.config = config
        
        # 数据加载器
        self.dataloader = dataloader
        self.val_loader = val_loader
    
    def train_epoch(self):
        self.encoder.eval()  # 编码器固定
        self.seg_head.train()
        
        total_loss = 0
        
        for batch in self.dataloader:
            inputs = batch['input'].to(self.device)
            targets = batch['target'].to(self.device)
            
            with torch.no_grad():
                features, _ = self.encoder(inputs)
            
            outputs = self.seg_head(features)
            
            # 这里简化为MSE损失，实际应用中可能需要更复杂的损失函数
            loss = torch.nn.functional.mse_loss(outputs, targets)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(self.dataloader)
    
    @torch.no_grad()
    def validate(self):
        self.encoder.eval()
        self.seg_head.eval()
        
        total_loss = 0
        
        for batch in self.val_loader:
            inputs = batch['input'].to(self.device)
            targets = batch['target'].to(self.device)
            
            features, _ = self.encoder(inputs)
            outputs = self.seg_head(features)
            
            loss = torch.nn.functional.mse_loss(outputs, targets)
            total_loss += loss.item()
        
        return total_loss / len(self.val_loader)
    
    def run(self):
        epochs = self.config['training']['epochs']
        for epoch in range(epochs):
            train_loss = self.train_epoch()
            val_loss = self.validate()
            
            print(f"Epoch {epoch}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")