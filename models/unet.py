import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    """基础卷积块：Conv -> BN -> ReLU -> Conv -> BN -> ReLU"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)

class Encoder(nn.Module):
    """UNet编码器，可单独导出用于下游任务"""
    def __init__(self, in_ch=1, base_ch=64, bilinear=True):
        super().__init__()
        self.inc = ConvBlock(in_ch, base_ch)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(base_ch, base_ch*2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(base_ch*2, base_ch*4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(base_ch*4, base_ch*8))
        
        factor = 2 if bilinear else 1
        self.down4 = nn.Sequential(
            nn.MaxPool2d(2), 
            ConvBlock(base_ch*8, base_ch*16 // factor)
        )
        
        self.channels = [base_ch, base_ch*2, base_ch*4, base_ch*8, base_ch*16//factor]
    
    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        return x5, [x1, x2, x3, x4]  # 返回 bottleneck 和 skip connections

class Decoder(nn.Module):
    """UNet解码器"""
    def __init__(self, base_ch=64, out_ch=1, bilinear=True):
        super().__init__()
        factor = 2 if bilinear else 1
        
        self.up1 = self._upsample(base_ch*16, base_ch*8//factor, bilinear)
        self.up2 = self._upsample(base_ch*8, base_ch*4//factor, bilinear)
        self.up3 = self._upsample(base_ch*4, base_ch*2//factor, bilinear)
        self.up4 = self._upsample(base_ch*2, base_ch, bilinear)
        
        self.outc = nn.Conv2d(base_ch, out_ch, kernel_size=1)
    
    def _upsample(self, in_ch, out_ch, bilinear):
        if bilinear:
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                ConvBlock(in_ch, out_ch)
            )
        else:
            return nn.Sequential(
                nn.ConvTranspose2d(in_ch, in_ch//2, 2, stride=2),
                ConvBlock(in_ch//2, out_ch)
            )
    
    def forward(self, x, skip_features):
        x = self._concat_skip(self.up1, x, skip_features[3])
        x = self._concat_skip(self.up2, x, skip_features[2])
        x = self._concat_skip(self.up3, x, skip_features[1])
        x = self._concat_skip(self.up4, x, skip_features[0])
        return self.outc(x)
    
    def _concat_skip(self, up_module, x1, x2):
        x1 = up_module[0](x1)  # upsample
        # 尺寸对齐
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX//2, diffX-diffX//2, diffY//2, diffY-diffY//2])
        x = torch.cat([x2, x1], dim=1)
        return up_module[1](x)  # conv block

class UNet(nn.Module):
    """完整UNet，支持预训练掩码token"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        in_ch = config['model']['in_channels']
        out_ch = config['model']['out_channels']
        base_ch = config['model']['base_channels']
        bilinear = config['model']['bilinear']
        
        self.encoder = Encoder(in_ch, base_ch, bilinear)
        self.decoder = Decoder(base_ch, out_ch, bilinear)
        
        # 可学习的掩码token
        self.mask_token = nn.Parameter(torch.randn(1, in_ch, 1, 1))

    def forward(self, x, mask=None):
        if mask is not None and self.training:
            # 将掩码位置替换为可学习的掩码token
            x = x * (1 - mask) + self.mask_token * mask

        bottleneck, skips = self.encoder(x)
        out = self.decoder(bottleneck, skips)
        return out
    
    def get_encoder(self):
        """提取编码器用于下游任务"""
        return self.encoder
    
    def freeze_encoder(self):
        """冻结编码器（微调时使用）"""
        for param in self.encoder.parameters():
            param.requires_grad = False