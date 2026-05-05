import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset_loader import FieldDataset, split_dataset
from tqdm import tqdm
from metrics import calculate_metric  # 请确保目录下有 metrics.py
import pandas as pd
from torch.amp import autocast, GradScaler
import os

# 清理显存与缓存
torch.cuda.empty_cache()
torch.cuda.ipc_collect()


# ==========================================
# 0. 初始化函数 (Kaiming Init)
# ==========================================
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


# ==========================================
# 1. 辅助模块：Self-Attention (自注意力机制)
# ==========================================
class SelfAttention(nn.Module):
    def __init__(self, in_channels):
        super(SelfAttention, self).__init__()
        self.query = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch_size, channels, height, width = x.size()
        # 计算 Query, Key, Value
        proj_query = self.query(x).view(batch_size, -1, height * width).permute(0, 2, 1)
        proj_key = self.key(x).view(batch_size, -1, height * width)
        attention = torch.bmm(proj_query, proj_key)
        attention = F.softmax(attention, dim=-1)
        proj_value = self.value(x).view(batch_size, -1, height * width)

        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch_size, channels, height, width)

        return self.gamma * out + x


# ==========================================
# 2. 生成器 (Generator) - 5层带Attention的U-Net
# ==========================================
class Generator(nn.Module):
    def __init__(self, input_channels=1, output_channels=1, output_size_hw=(96, 96)):
        super(Generator, self).__init__()
        self.output_channels = output_channels
        self.output_size_hw = output_size_hw

        # --- 编码器 (Encoder) ---
        # Layer 1
        self.enc1 = nn.Conv2d(input_channels, 64, kernel_size=3, stride=1, padding=1)
        self.enc1_bn = nn.BatchNorm2d(64)
        self.enc1_dropout = nn.Dropout2d(0.1)

        # Layer 2
        self.enc2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.enc2_bn = nn.BatchNorm2d(128)
        self.enc2_dropout = nn.Dropout2d(0.1)

        # Layer 3 (+Attention)
        self.enc3 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.enc3_bn = nn.BatchNorm2d(256)
        self.enc3_dropout = nn.Dropout2d(0.1)
        self.attention3 = SelfAttention(256)

        # Layer 4 (+Attention)
        self.enc4 = nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1)
        self.enc4_bn = nn.BatchNorm2d(512)
        self.enc4_dropout = nn.Dropout2d(0.1)
        self.attention4 = SelfAttention(512)

        # Layer 5 (+Attention)
        self.enc5 = nn.Conv2d(512, 512, kernel_size=3, stride=2, padding=1)
        self.enc5_bn = nn.BatchNorm2d(512)
        self.enc5_dropout = nn.Dropout2d(0.1)
        self.attention5 = SelfAttention(512)

        # 瓶颈层 (Bottleneck)
        self.bottleneck = nn.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1)
        self.bottleneck_bn = nn.BatchNorm2d(1024)
        self.bottleneck_dropout = nn.Dropout2d(0.1)

        # --- 解码器 (Decoder) ---
        # Up 0
        self.dec_up0 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec0 = nn.Conv2d(512 + 512, 512, kernel_size=3, stride=1, padding=1)
        self.dec0_bn = nn.BatchNorm2d(512)
        self.dec0_dropout = nn.Dropout2d(0.1)

        # Up 1
        self.dec_up1 = nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2)
        self.dec1 = nn.Conv2d(512 + 512, 256, kernel_size=3, stride=1, padding=1)
        self.dec1_bn = nn.BatchNorm2d(256)
        self.dec1_dropout = nn.Dropout2d(0.1)

        # Up 2
        self.dec_up2 = nn.ConvTranspose2d(256, 256, kernel_size=2, stride=2)
        self.dec2 = nn.Conv2d(256 + 256, 128, kernel_size=3, stride=1, padding=1)
        self.dec2_bn = nn.BatchNorm2d(128)
        self.dec2_dropout = nn.Dropout2d(0.1)

        # Up 3
        self.dec_up3 = nn.ConvTranspose2d(128, 128, kernel_size=2, stride=2)
        self.dec3 = nn.Conv2d(128 + 128, 64, kernel_size=3, stride=1, padding=1)
        self.dec3_bn = nn.BatchNorm2d(64)
        self.dec3_dropout = nn.Dropout2d(0.1)

        # Up 4
        self.dec_up4 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.dec4 = nn.Conv2d(64 + 64, 32, kernel_size=3, stride=1, padding=1)
        self.dec4_bn = nn.BatchNorm2d(32)
        self.dec4_dropout = nn.Dropout2d(0.1)

        self.final_conv = nn.Conv2d(32, self.output_channels, kernel_size=1)

    def _interpolate_if_needed(self, x, target_size):
        if x.shape[2:] != target_size:
            x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
        return x

    def forward(self, x):
        # Encoder
        enc1 = F.relu(self.enc1_bn(self.enc1(x)))
        enc1 = self.enc1_dropout(enc1)

        enc2 = F.relu(self.enc2_bn(self.enc2(enc1)))
        enc2 = self.enc2_dropout(enc2)

        enc3 = F.relu(self.enc3_bn(self.enc3(enc2)))
        enc3 = self.enc3_dropout(enc3)
        enc3 = self.attention3(enc3)

        enc4 = F.relu(self.enc4_bn(self.enc4(enc3)))
        enc4 = self.enc4_dropout(enc4)
        enc4 = self.attention4(enc4)

        enc5 = F.relu(self.enc5_bn(self.enc5(enc4)))
        enc5 = self.enc5_dropout(enc5)
        enc5 = self.attention5(enc5)

        bottleneck = F.relu(self.bottleneck_bn(self.bottleneck(enc5)))
        bottleneck = self.bottleneck_dropout(bottleneck)

        # Decoder (Skip Connections)
        up0 = self.dec_up0(bottleneck)
        up0 = self._interpolate_if_needed(up0, enc5.shape[2:])
        dec0 = torch.cat([up0, enc5], dim=1)
        dec0 = F.relu(self.dec0_bn(self.dec0(dec0)))
        dec0 = self.dec0_dropout(dec0)

        up1 = self.dec_up1(dec0)
        up1 = self._interpolate_if_needed(up1, enc4.shape[2:])
        dec1 = torch.cat([up1, enc4], dim=1)
        dec1 = F.relu(self.dec1_bn(self.dec1(dec1)))
        dec1 = self.dec1_dropout(dec1)

        up2 = self.dec_up2(dec1)
        up2 = self._interpolate_if_needed(up2, enc3.shape[2:])
        dec2 = torch.cat([up2, enc3], dim=1)
        dec2 = F.relu(self.dec2_bn(self.dec2(dec2)))
        dec2 = self.dec2_dropout(dec2)

        up3 = self.dec_up3(dec2)
        up3 = self._interpolate_if_needed(up3, enc2.shape[2:])
        dec3 = torch.cat([up3, enc2], dim=1)
        dec3 = F.relu(self.dec3_bn(self.dec3(dec3)))
        dec3 = self.dec3_dropout(dec3)

        up4 = self.dec_up4(dec3)
        up4 = self._interpolate_if_needed(up4, enc1.shape[2:])
        dec4 = torch.cat([up4, enc1], dim=1)
        dec4 = F.relu(self.dec4_bn(self.dec4(dec4)))
        dec4 = self.dec4_dropout(dec4)

        out = self.final_conv(dec4)
        out = self._interpolate_if_needed(out, self.output_size_hw)
        out = torch.sigmoid(out)
        return out


# ==========================================
# 3. 判别器 (Discriminator) - PatchGAN
# ==========================================
class PatchGANDiscriminator(nn.Module):
    def __init__(self, in_channels=1):
        super(PatchGANDiscriminator, self).__init__()

        def discriminator_block(in_filters, out_filters, kernel_size=4, stride=2, padding=1, normalize=True,
                                add_dropout=True):
            layers = [nn.Conv2d(in_filters, out_filters, kernel_size, stride, padding, bias=False)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            if add_dropout:
                layers.append(nn.Dropout2d(0.1))
            return layers

        self.model = nn.Sequential(
            *discriminator_block(in_channels, 64, normalize=False),  # Layer 1
            *discriminator_block(64, 128),  # Layer 2
            *discriminator_block(128, 256),  # Layer 3
            *discriminator_block(256, 512, stride=1, padding=1),  # Layer 4
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1)  # Output Layer
        )

    def forward(self, img):
        return self.model(img)


# ==========================================
# 4. 训练函数
# ==========================================
def train_gan(generator, discriminator, train_loader, test_loader, epochs, device, save_dir):
    generator.to(device)
    discriminator.to(device)

    # 差异化学习率配置
    optimizer_G = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999), weight_decay=1e-5)
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=1e-4, betas=(0.5, 0.999), weight_decay=1e-5)

    scheduler_G = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_G, T_max=epochs)
    scheduler_D = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_D, T_max=epochs)

    scaler_G = GradScaler()
    scaler_D = GradScaler()

    loss_data = []
    best_test_mse = float('inf')
    best_epoch = 0

    # 损失函数定义
    criterion_mse = nn.MSELoss()
    criterion_mae = nn.L1Loss()
    criterion_gan = nn.BCEWithLogitsLoss()  # 配合PatchGAN使用

    # 动态获取PatchGAN输出形状
    dummy_input_D = torch.randn(1, 1, 96, 96).to(device)
    with torch.no_grad():
        D_out_shape = discriminator(dummy_input_D).shape
    print(f"Discriminator output patch shape: {D_out_shape}")

    # 标签平滑参数
    REAL_LABEL_SMOOTH_VAL = 0.9
    FAKE_LABEL_SMOOTH_VAL = 0.1

    for epoch in range(1, epochs + 1):
        generator.train()
        discriminator.train()

        total_train_loss_G = 0
        total_train_loss_D = 0
        total_train_mse = 0.0
        total_train_mae = 0.0

        for field_in, field_out in tqdm(train_loader, desc=f'Epoch {epoch}/{epochs}', leave=False):
            field_in = field_in.to(device).unsqueeze(1)  # [B, 1, 96, 96]
            field_out = field_out.to(device).unsqueeze(1)  # [B, 1, 96, 96]
            batch_size = field_in.size(0)

            # 创建平滑标签 Tensor
            smooth_real_label = torch.full((batch_size, D_out_shape[1], D_out_shape[2], D_out_shape[3]),
                                           REAL_LABEL_SMOOTH_VAL, device=device)
            smooth_fake_label = torch.full((batch_size, D_out_shape[1], D_out_shape[2], D_out_shape[3]),
                                           FAKE_LABEL_SMOOTH_VAL, device=device)

            # --- 生成器前向预测 ---
            with autocast(device_type=device):
                pred_field = generator(field_in)

            # =======================
            #  训练 判别器 (D)
            # =======================
            optimizer_D.zero_grad()
            with autocast(device_type=device):
                # 真实样本 -> 目标趋向 0.9
                real_output = discriminator(field_out)
                loss_D_real = criterion_gan(real_output, smooth_real_label)

                # 生成样本 -> 目标趋向 0.1
                fake_output = discriminator(pred_field.detach())  # 注意 detach
                loss_D_fake = criterion_gan(fake_output, smooth_fake_label)

                loss_D = (loss_D_real + loss_D_fake) / 2

            scaler_D.scale(loss_D).backward()
            scaler_D.step(optimizer_D)
            scaler_D.update()
            total_train_loss_D += loss_D.item()

            # =======================
            #  训练 生成器 (G)
            # =======================
            optimizer_G.zero_grad()
            with autocast(device_type=device):
                # 对抗损失: G希望 D 判断生成样本为真 (目标趋向 0.9)
                fake_output_for_G = discriminator(pred_field)
                loss_G_gan = criterion_gan(fake_output_for_G, smooth_real_label)

                # 物理内容损失
                loss_G_mse = criterion_mse(pred_field, field_out)
                loss_G_mae = criterion_mae(pred_field, field_out)

                # 总损失 (加权和)
                loss_G = loss_G_gan + 25.0 * loss_G_mse + 35.0 * loss_G_mae

            scaler_G.scale(loss_G).backward()
            scaler_G.step(optimizer_G)
            scaler_G.update()

            total_train_loss_G += loss_G.item()
            total_train_mse += loss_G_mse.item()
            total_train_mae += loss_G_mae.item()

            del field_in, field_out, pred_field, smooth_real_label, smooth_fake_label
            del real_output, fake_output, fake_output_for_G, loss_G, loss_D
            torch.cuda.empty_cache()

        scheduler_G.step()
        scheduler_D.step()

        avg_loss_G = total_train_loss_G / len(train_loader)
        avg_loss_D = total_train_loss_D / len(train_loader)
        avg_mse = total_train_mse / len(train_loader)
        avg_mae = total_train_mae / len(train_loader)

        print(f'Epoch {epoch}/{epochs}, Loss_G: {avg_loss_G:.4f}, Loss_D: {avg_loss_D:.4f}, '
              f'MSE: {avg_mse:.6f}, MAE: {avg_mae:.6f}, LR_G: {scheduler_G.get_last_lr()[0]:.2e}')

        # =======================
        #      测试循环
        # =======================
        generator.eval()
        total_test_mse = 0
        all_metrics = {}

        with torch.no_grad():
            for field_in, field_out in tqdm(test_loader, desc=f'Testing Epoch {epoch}/{epochs}', leave=False):
                field_in = field_in.to(device).unsqueeze(1)
                field_out = field_out.to(device).unsqueeze(1)

                with autocast(device_type=device):
                    pred_field = generator(field_in)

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
            print(f'Epoch {epoch}, Test MSE: {avg_test_mse:.6f}')

            for key in all_metrics:
                all_metrics[key] /= len(test_loader)
                # print(f"  {key}: {all_metrics[key]:.6f}")

        # 记录日志
        loss_data.append({
            'epoch': epoch,
            'train_loss_G': avg_loss_G,
            'train_loss_D': avg_loss_D,
            'train_mse': avg_mse,
            'train_mae': avg_mae,
            'test_mse': avg_test_mse,
            **{f'test_{k}': v for k, v in all_metrics.items()}
        })

        # 定期保存历史记录
        if epoch % 200 == 0 or epoch == epochs:
            loss_df = pd.DataFrame(loss_data)
            loss_df.to_excel(f'{save_dir}/loss_history_epoch.xlsx', index=False)
            print(f'Logs saved to {save_dir}/loss_history_epoch.xlsx')

        # 保存最佳模型
        if avg_test_mse < best_test_mse:
            best_test_mse = avg_test_mse
            best_epoch = epoch
            best_model_state = {
                'generator_state_dict': generator.state_dict(),
                'discriminator_state_dict': discriminator.state_dict(),
                'epoch': epoch,
                'test_mse': avg_test_mse,
            }
            torch.save(best_model_state, f'{save_dir}/best_model.pth')
            print(f'New best model saved at epoch {epoch} with test MSE: {avg_test_mse:.6f}')

    # 训练结束保存最终日志
    final_loss_df = pd.DataFrame(loss_data)
    final_loss_df.to_excel(f'{save_dir}/loss_history_final.xlsx', index=False)
    print(f'Training completed. Best MSE: {best_test_mse:.6f} at epoch {best_epoch}')


# ==========================================
# 5. 主函数
# ==========================================
def main():
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:512"
    torch.manual_seed(42)

    # 模型参数
    input_channels = 1
    output_channels = 1
    output_size_hw = (96, 96)

    # 初始化模型
    generator = Generator(input_channels=input_channels, output_channels=output_channels, output_size_hw=output_size_hw)
    discriminator = PatchGANDiscriminator(in_channels=output_channels)  # 判别器输入单通道(预测图或真图)

    # 权重初始化
    generator.apply(lambda m: weights_init_kaiming(m, nonlinearity='relu', params=0))
    discriminator.apply(lambda m: weights_init_kaiming(m, nonlinearity='leaky_relu', params=0.2))

    # 数据路径
    data_dir = "E:/%/preprocessed_data.h5"
    save_dir = 'E:/%/model_training_GAN/'
    os.makedirs(save_dir, exist_ok=True)

    # 加载数据
    dataset = FieldDataset(data_dir)
    train_dataset, test_dataset = split_dataset(dataset, test_size=0.3, random_state=42)

    # Batch Size 设置
    batch_size = 128
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # 开始训练
    train_gan(generator, discriminator, train_loader, test_loader, epochs=4000, device=device, save_dir=save_dir)


if __name__ == "__main__":
    main()