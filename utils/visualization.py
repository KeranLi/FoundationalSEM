import torch
import torchvision
import matplotlib.pyplot as plt
import numpy as np

def visualize_reconstruction(original, masked, reconstructed, mask, save_path=None, num_samples=4):
    """
    可视化：原图 | 掩码 | 被掩码的输入 | 重建结果 | 差异图
    """
    num_samples = min(num_samples, original.size(0))
    
    fig, axes = plt.subplots(num_samples, 5, figsize=(20, 4*num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        # 转换为numpy [H, W]
        orig = original[i].squeeze().cpu().numpy()
        mask_img = mask[i].squeeze().cpu().numpy()
        mask_in = masked[i].squeeze().cpu().numpy()
        recon = reconstructed[i].squeeze().detach().cpu().numpy()
        diff = np.abs(orig - recon)
        
        # 反归一化 (假设mean=0.5, std=0.5)
        orig = (orig * 0.5 + 0.5) * 255
        mask_in = (mask_in * 0.5 + 0.5) * 255
        recon = np.clip((recon * 0.5 + 0.5) * 255, 0, 255)
        diff = diff * 255
        
        axes[i, 0].imshow(orig, cmap='gray', vmin=0, vmax=255)
        axes[i, 0].set_title('Original')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(mask_img, cmap='gray')
        axes[i, 1].set_title('Mask')
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(mask_in, cmap='gray', vmin=0, vmax=255)
        axes[i, 2].set_title('Masked Input')
        axes[i, 2].axis('off')
        
        axes[i, 3].imshow(recon, cmap='gray', vmin=0, vmax=255)
        axes[i, 3].set_title('Reconstructed')
        axes[i, 3].axis('off')
        
        im = axes[i, 4].imshow(diff, cmap='hot', vmin=0, vmax=50)
        axes[i, 4].set_title('Difference')
        axes[i, 4].axis('off')
        plt.colorbar(im, ax=axes[i, 4], fraction=0.046)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()