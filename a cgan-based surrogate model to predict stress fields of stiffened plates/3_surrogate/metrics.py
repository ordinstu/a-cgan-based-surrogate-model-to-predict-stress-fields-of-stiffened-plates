import torch
import torch.nn.functional as F # 新增：用于图像下采样
import math
from pytorch_msssim import ssim, ms_ssim


def psnr(reconstructed, original, max_val=1.0):
    mse = torch.mean((reconstructed - original) ** 2, dim=[1, 2, 3])  # 每张图像的 MSE
    psnr_values = 20 * torch.log10(max_val / torch.sqrt(mse + 1e-10))  # 避免除零
    return torch.mean(psnr_values).item()


def calculate_ms_ssim(reconstructed, original):
    levels = 3
    base_weights = torch.tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333], device=reconstructed.device)

    if levels > len(base_weights):
        raise ValueError(f"Desired levels ({levels}) exceed available base_weights ({len(base_weights)}).")
    ms_ssim_weights = base_weights[:levels] / base_weights[:levels].sum()
    mssim_val = 0.0
    current_reconstructed = reconstructed
    current_original = original

    try:
        for i in range(levels):
            current_level_ssim = ssim(current_reconstructed, current_original,
                                      data_range=1.0, size_average=True)  # 使用单尺度SSIM
            mssim_val += current_level_ssim * ms_ssim_weights[i]
            if i < levels - 1:
                current_reconstructed = F.avg_pool2d(current_reconstructed, kernel_size=2, stride=2)
                current_original = F.avg_pool2d(current_original, kernel_size=2, stride=2)
                if min(current_reconstructed.shape[2], current_reconstructed.shape[3]) < 11:
                    break
        return mssim_val.item()

    except Exception as e:
        print(f"Warning: MS-SSIM calculation failed due to: {e}. Returning NaN for MS_SSIM.")
        return float('nan')



def calculate_r2(reconstructed, original):
    batch_size = original.size(0)
    original_ = original.permute(0, 2, 3, 1).reshape(batch_size, -1, 1)  # (batch_size, H*W, 1)
    reconstructed_ = reconstructed.permute(0, 2, 3, 1).reshape(batch_size, -1, 1)
    y_mean = torch.mean(original_, dim=1, keepdim=True)  # (batch_size, 1, 1)
    ss_total = torch.sum((original_ - y_mean) ** 2, dim=1)  # (batch_size, 1)
    ss_res = torch.sum((original_ - reconstructed_) ** 2, dim=1)  # (batch_size, 1)
    r2 = 1 - (ss_res / (ss_total + 1e-10))  # (batch_size, 1)
    r2[ss_total == 0] = 1.0  # 处理除零情况
    return torch.mean(r2).item()



def calculate_rmse(reconstructed, original):
    mse = torch.mean((reconstructed - original) ** 2, dim=[1, 2, 3])
    rmse = torch.sqrt(mse)
    return torch.mean(rmse).item()


def calculate_mae(reconstructed, original):
    return torch.mean(torch.abs(reconstructed - original)).item()



def calculate_ppae(reconstructed, original):
    pae = torch.max(torch.abs(reconstructed - original).view(original.size(0), -1), dim=1)[0]
    max_original = torch.max(original.view(original.size(0), -1), dim=1)[0]
    ppae_values = pae / (max_original + 1e-10)  # 避免除零
    return torch.mean(ppae_values).item()


def calculate_metric(reconstructed, original):
    reconstructed = reconstructed.float()
    original = original.float()
    metrics = {
        "PSNR": psnr(reconstructed, original),  # SNR
        "MS_SSIM": calculate_ms_ssim(reconstructed, original),  # SSIM
        "R2": calculate_r2(reconstructed, original),  # R2
        "RMSE": calculate_rmse(reconstructed, original),
        "MAE": calculate_mae(reconstructed, original),
        "PPAE": calculate_ppae(reconstructed, original), # PAE
    }
    return metrics

