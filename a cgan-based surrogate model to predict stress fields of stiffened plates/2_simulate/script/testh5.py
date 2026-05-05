import h5py
import numpy as np
import matplotlib.pyplot as plt

# HDF5 文件路径
h5_file = "E:/%/preprocessed_data.h5"

# 打开 HDF5 文件
with h5py.File(h5_file, 'r') as h5f:
    # 打印归一化参数
    print("Normalization parameters:")
    print(f"field_in_min: {h5f['field_in_min'][()]:.4f}")
    print(f"field_in_max: {h5f['field_in_max'][()]:.4f}")
    print(f"field_out_min: {h5f['field_out_min'][()]:.4f}")
    print(f"field_out_max: {h5f['field_out_max'][()]:.4f}")

    # 检查第一个样本的数据形状
    print("\nSample data (sample_0):")
    sample = h5f['sample_0']
    print(f"field_in shape: {sample['field_in'].shape}")  # 预期 [96, 96]
    print(f"field_out shape: {sample['field_out'].shape}")  # 预期 [96, 96]

    # 统计总样本数量
    total_samples = len([k for k in h5f.keys() if k.startswith('sample_')])
    print(f"\nTotal samples: {total_samples}")

    # 验证所有样本的 field_in 和 field_out 数据范围
    print("\nValidating field normalization:")
    all_field_in = []
    all_field_out = []
    for i in range(total_samples):
        sample = h5f[f'sample_{i}']
        all_field_in.append(sample['field_in'][:])
        all_field_out.append(sample['field_out'][:])

    all_field_in = np.stack(all_field_in, axis=0)  # [N, 96, 96]
    all_field_out = np.stack(all_field_out, axis=0)  # [N, 96, 96]

    computed_in_min = np.min(all_field_in)
    computed_in_max = np.max(all_field_in)
    computed_out_min = np.min(all_field_out)
    computed_out_max = np.max(all_field_out)

    print(f"All samples field_in: computed_min={computed_in_min:.4f}, computed_max={computed_in_max:.4f}")
    print(f"All samples field_out: computed_min={computed_out_min:.4f}, computed_max={computed_out_max:.4f}")

    # 可视化前 10 个样本
    print("\nVisualizing first 20 samples...")
    num_visualize = min(20, total_samples)
    fig, axes = plt.subplots(num_visualize, 2, figsize=(10, 5 * num_visualize), dpi=100)

    for i in range(num_visualize):
        sample = h5f[f'sample_{i}']
        field_in = sample['field_in'][:]  # [96, 96]
        field_out = sample['field_out'][:]  # [96, 96]

        # 输入强度场可视化（左列）
        ax_in = axes[i, 0] if num_visualize > 1 else axes[0]
        im_in = ax_in.imshow(field_in, cmap='jet', origin='lower')
        ax_in.set_title(f'Sample {i} - Input Field')
        ax_in.set_xlabel('X')
        ax_in.set_ylabel('Y')
        fig.colorbar(im_in, ax=ax_in, label='Intensity')

        # 输出应力场可视化（右列）
        ax_out = axes[i, 1] if num_visualize > 1 else axes[1]
        im_out = ax_out.imshow(field_out, cmap='jet', origin='lower')
        ax_out.set_title(f'Sample {i} - Output Field')
        ax_out.set_xlabel('X')
        ax_out.set_ylabel('Y')
        fig.colorbar(im_out, ax=ax_out, label='Stress')

    plt.tight_layout()
    output_image = "E:/%/visualization-20.png"
    plt.savefig(output_image, bbox_inches='tight')
    plt.close()
    print(f"Visualization saved to {output_image}")