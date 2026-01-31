import torch
import torch.nn.functional as F
from tqdm import tqdm
from ..utils.checkpoint import save_checkpoint
from ..utils.visualization import visualize_reconstruction

class PretrainEngine:
    def __init__(self, model, dataloader, val_loader, config, device):
        self.model = model.to(device)
        self.dataloader = dataloader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # 优化器
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config['training']['lr'],
            weight_decay=config['training']['weight_decay']
        )
        
        # 学习率调度
        self.scheduler = self._build_scheduler()
        
        # 损失函数
        self.criterion = self._build_criterion()
        
        self.epoch = 0
        self.best_loss = float('inf')
    
    def _build_scheduler(self):
        total_steps = len(self.dataloader) * self.config['training']['epochs']
        warmup_steps = len(self.dataloader) * self.config['training']['warmup_epochs']
        
        def lr_lambda(step):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))
        
        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
    
    def _build_criterion(self):
        loss_type = self.config['loss']['loss_type']
        if loss_type == 'mse':
            return torch.nn.MSELoss(reduction='none')
        elif loss_type == 'l1':
            return torch.nn.L1Loss(reduction='none')
        elif loss_type == 'smooth_l1':
            return torch.nn.SmoothL1Loss(reduction='none')
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(self.dataloader, desc=f"Epoch {self.epoch}")
        for batch_idx, batch in enumerate(pbar):
            input_imgs = batch['input'].to(self.device)
            targets = batch['target'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # 前向
            outputs = self.model(input_imgs)
            
            # 计算损失
            loss_matrix = self.criterion(outputs, targets)
            
            # 加权：掩码区域权重高
            w_masked = self.config['loss']['masked_weight']
            w_visible = self.config['loss']['visible_weight']
            
            loss = (w_masked * (loss_matrix * masks).sum() + 
                   w_visible * (loss_matrix * (1 - masks)).sum()) / masks.numel()
            
            # 反向
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            
            if batch_idx % self.config['training']['log_freq'] == 0:
                pbar.set_postfix({'loss': loss.item(), 'lr': self.scheduler.get_last_lr()[0]})
        
        return total_loss / len(self.dataloader)
    
    @torch.no_grad()
    def validate(self):
        self.model.eval()
        total_loss = 0
        
        for batch in self.val_loader:
            input_imgs = batch['input'].to(self.device)
            targets = batch['target'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            outputs = self.model(input_imgs)
            loss_matrix = self.criterion(outputs, targets)
            loss = (loss_matrix * masks).sum() / masks.sum()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        
        # 保存可视化结果
        if self.val_loader is not None:
            self._save_visualization(batch, outputs)
        
        return avg_loss
    
    def _save_visualization(self, batch, outputs):
        import os
        vis_dir = os.path.join(self.config['project']['output_dir'], 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)
        
        vis_path = os.path.join(vis_dir, f'epoch_{self.epoch}.png')
        visualize_reconstruction(
            batch['target'], 
            batch['input'], 
            outputs, 
            batch['mask'],
            save_path=vis_path
        )
    
    def run(self):
        print(f"Start training from epoch {self.epoch}")
        
        for epoch in range(self.epoch, self.config['training']['epochs']):
            self.epoch = epoch
            train_loss = self.train_epoch()
            val_loss = self.validate()
            
            print(f"Epoch {epoch}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")
            
            # 保存最佳模型
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.save_checkpoint('best_model.pth')
            
            # 定期保存
            if epoch % self.config['training']['save_freq'] == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pth')
    
    def save_checkpoint(self, filename):
        path = os.path.join(self.config['project']['output_dir'], filename)
        save_checkpoint({
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_loss': self.best_loss,
            'config': self.config
        }, path)