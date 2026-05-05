import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset_loader import FieldDataset, split_dataset
from tqdm import tqdm
from metrics import calculate_metric
import pandas as pd
from torch.amp import autocast, GradScaler
import os

torch.cuda.empty_cache()
torch.cuda.ipc_collect()

# Kaiming He Initialization function
def weights_init_kaiming(m, nonlinearity='relu', params=0):
    classname = m.__class__.__name__
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(m.weight, a=params, mode='fan_in', nonlinearity=nonlinearity)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, a=params, mode='fan_in', nonlinearity=nonlinearity)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
        if m.weight is not None:
            nn.init.normal_(m.weight, 1.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)

# 改进的U-Net模型
class surrogateModel(nn.Module):
    def __init__(self, input_channels=1, output_channels=1, output_size_hw=(96, 96)):
        super(surrogateModel, self).__init__()
        self.output_channels = output_channels
        self.output_size_hw = output_size_hw

        # 编码器路径
        self.enc1 = nn.Conv2d(input_channels, 64, kernel_size=3, stride=1, padding=1)
        self.enc1_bn = nn.BatchNorm2d(64)
        self.enc1_dropout = nn.Dropout2d(0.1)

        self.enc2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.enc2_bn = nn.BatchNorm2d(128)
        self.enc2_dropout = nn.Dropout2d(0.1)

        self.enc3 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.enc3_bn = nn.BatchNorm2d(256)
        self.enc3_dropout = nn.Dropout2d(0.1)

        self.enc4 = nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1)
        self.enc4_bn = nn.BatchNorm2d(512)
        self.enc4_dropout = nn.Dropout2d(0.1)

        self.bottleneck = nn.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1)
        self.bottleneck_bn = nn.BatchNorm2d(1024)
        self.bottleneck_dropout = nn.Dropout2d(0.1)

        # 解码器路径
        self.dec_up0 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec0 = nn.Conv2d(512 + 512, 512, kernel_size=3, stride=1, padding=1)
        self.dec0_bn = nn.BatchNorm2d(512)
        self.dec0_dropout = nn.Dropout2d(0.1)

        self.dec_up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec1 = nn.Conv2d(256 + 256, 256, kernel_size=3, stride=1, padding=1)
        self.dec1_bn = nn.BatchNorm2d(256)
        self.dec1_dropout = nn.Dropout2d(0.1)

        self.dec_up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = nn.Conv2d(128 + 128, 128, kernel_size=3, stride=1, padding=1)
        self.dec2_bn = nn.BatchNorm2d(128)
        self.dec2_dropout = nn.Dropout2d(0.1)

        self.dec_up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec3 = nn.Conv2d(64 + 64, 64, kernel_size=3, stride=1, padding=1)
        self.dec3_bn = nn.BatchNorm2d(64)
        self.dec3_dropout = nn.Dropout2d(0.1)

        self.final_conv = nn.Conv2d(64, self.output_channels, kernel_size=1)

    def _interpolate_if_needed(self, x, target_size):
        if x.shape[2:] != target_size:
            x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
        return x

    def forward(self, x):
        enc1 = F.relu(self.enc1_bn(self.enc1(x)))
        enc1 = self.enc1_dropout(enc1)
        enc2 = F.relu(self.enc2_bn(self.enc2(enc1)))
        enc2 = self.enc2_dropout(enc2)
        enc3 = F.relu(self.enc3_bn(self.enc3(enc2)))
        enc3 = self.enc3_dropout(enc3)
        enc4 = F.relu(self.enc4_bn(self.enc4(enc3)))
        enc4 = self.enc4_dropout(enc4)
        bottleneck = F.relu(self.bottleneck_bn(self.bottleneck(enc4)))
        bottleneck = self.bottleneck_dropout(bottleneck)

        up0 = self.dec_up0(bottleneck)
        up0 = self._interpolate_if_needed(up0, enc4.shape[2:])
        dec0 = torch.cat([up0, enc4], dim=1)
        dec0 = F.relu(self.dec0_bn(self.dec0(dec0)))
        dec0 = self.dec0_dropout(dec0)

        up1 = self.dec_up1(dec0)
        up1 = self._interpolate_if_needed(up1, enc3.shape[2:])
        dec1 = torch.cat([up1, enc3], dim=1)
        dec1 = F.relu(self.dec1_bn(self.dec1(dec1)))
        dec1 = self.dec1_dropout(dec1)

        up2 = self.dec_up2(dec1)
        up2 = self._interpolate_if_needed(up2, enc2.shape[2:])
        dec2 = torch.cat([up2, enc2], dim=1)
        dec2 = F.relu(self.dec2_bn(self.dec2(dec2)))
        dec2 = self.dec2_dropout(dec2)

        up3 = self.dec_up3(dec2)
        up3 = self._interpolate_if_needed(up3, enc1.shape[2:])
        dec3 = torch.cat([up3, enc1], dim=1)
        dec3 = F.relu(self.dec3_bn(self.dec3(dec3)))
        dec3 = self.dec3_dropout(dec3)

        out = self.final_conv(dec3)
        out = self._interpolate_if_needed(out, self.output_size_hw)
        out = torch.sigmoid(out)
        return out

# 训练函数
def train(model, train_loader, test_loader, epochs, device, save_dir):
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4, betas=(0.5, 0.999), weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = GradScaler()

    loss_data = []
    best_test_mse = float('inf')
    best_epoch = 0

    criterion_mse = nn.MSELoss()

    for epoch in range(1, epochs + 1):

        # 训练循环
        model.train()
        total_train_loss = 0
        total_train_mse = 0.0

        for field_in, field_out in tqdm(train_loader, desc=f'Epoch {epoch}/{epochs}', leave=False):
            field_in = field_in.to(device).unsqueeze(1)  # [B, 1, 96, 96]
            field_out = field_out.to(device).unsqueeze(1)  # [B, 1, 96, 96]
            batch_size = field_in.size(0)

            optimizer.zero_grad()
            with autocast(device_type=device):
                pred_field = model(field_in)
                loss_mse = criterion_mse(pred_field, field_out)
                loss = loss_mse

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_train_loss += loss.item()
            total_train_mse += loss_mse.item()

            del field_in, field_out, pred_field, loss_mse, loss
            torch.cuda.empty_cache()

        scheduler.step()

        avg_train_loss = total_train_loss / len(train_loader)
        avg_train_mse = total_train_mse / len(train_loader)

        print(f'Epoch {epoch}/{epochs}, Train Loss: {avg_train_loss:.6f}, Train MSE: {avg_train_mse:.6f}, '
              f'LR: {scheduler.get_last_lr()[0]:.2e}')


        # 测试循环
        model.eval()
        total_test_mse = 0
        all_metrics = {}

        with torch.no_grad():
            for field_in, field_out in tqdm(test_loader, desc=f'Testing Epoch {epoch}/{epochs}', leave=False):
                field_in = field_in.to(device).unsqueeze(1)  # [B, 1, 96, 96]
                field_out = field_out.to(device).unsqueeze(1)  # [B, 1, 96, 96]
                with autocast(device_type=device):
                    pred_field = model(field_in)
                test_mse_loss = criterion_mse(pred_field, field_out)
                total_test_mse += test_mse_loss.item()
                current_metrics = calculate_metric(pred_field, field_out)
                for key, value in current_metrics.items():
                    if key not in all_metrics:
                        all_metrics[key] = 0.0
                    all_metrics[key] += value

                del field_in, field_out, pred_field, test_mse_loss
                torch.cuda.empty_cache()

            avg_test_mse = total_test_mse / len(test_loader)
            print(f'Epoch {epoch}, Test MSE Loss: {avg_test_mse:.6f}')
            print("Test Metrics:")
            for key in all_metrics:
                all_metrics[key] /= len(test_loader)
                print(f"  {key}: {all_metrics[key]:.6f}")

        loss_data.append({
            'epoch': epoch,
            'train_loss': avg_train_loss,
            'train_mse': avg_train_mse,
            'test_mse': avg_test_mse,
            **{f'test_{k}': v for k, v in all_metrics.items()}
        })

        if epoch % 200 == 0 or epoch == epochs:
            loss_df = pd.DataFrame(loss_data)
            loss_df.to_excel(f'{save_dir}/loss_history_epoch.xlsx', index=False)
            print(f'Loss values saved to {save_dir}/loss_history_epoch.xlsx')

        if avg_test_mse < best_test_mse:
            best_test_mse = avg_test_mse
            best_epoch = epoch
            best_model_state = {
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'test_mse': avg_test_mse,
            }
            torch.save(best_model_state, f'{save_dir}/best_model.pth')
            print(f'New best model saved at epoch {epoch} with test MSE: {avg_test_mse:.6f}')

    final_loss_df = pd.DataFrame(loss_data)
    final_loss_df.to_excel(f'{save_dir}/loss_history_final.xlsx', index=False)
    print(f'Final loss values saved to {save_dir}/loss_history_final.xlsx')
    print(f'Best model achieved test MSE: {best_test_mse:.6f} at epoch {best_epoch}')

# 主函数
def main():
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:512"
    torch.manual_seed(42)

    # 模型参数
    input_channels = 1  # field_in 为单通道输入
    output_channels = 1  # 预测 field_out
    output_size_hw = (96, 96)  # 适配 96x96 数据

    # 初始化模型
    model = surrogateModel(input_channels=input_channels, output_channels=output_channels, output_size_hw=output_size_hw)

    # Apply Kaiming He initialization
    model.apply(lambda m: weights_init_kaiming(m, nonlinearity='relu', params=0))

    # 数据路径和保存目录
    data_dir = "E:/%/preprocessed_data.h5"
    save_dir = 'E:/%/model_training_unet/'
    os.makedirs(save_dir, exist_ok=True)

    # 加载数据集
    dataset = FieldDataset(data_dir)
    train_dataset, test_dataset = split_dataset(dataset, test_size=0.3, random_state=42)
    batch_size = 128
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    train(model, train_loader, test_loader, epochs=4000, device=device, save_dir=save_dir)
    print('Training completed')

if __name__ == "__main__":
    main()