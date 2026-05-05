import pandas as pd
import numpy as np
import h5py
import os
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import argparse

def process_sample(args):
    """
    处理单个样本的数据，读取输入强度场和输出应力场。

    Args:
        args: Tuple (idx, data_dir)
            - idx: 样本索引（从 0 开始，对应 load_input_<idx>.xlsx 和 mises_stress_output_<idx>.xlsx）
            - data_dir: 数据目录路径

    Returns:
        dict: 包含样本数据和索引的字典
    """
    idx, data_dir = args
    try:
        # 读取输入强度场（load_input_<idx>.xlsx）
        input_file = os.path.join(data_dir, f"load_input_{idx}.xlsx")
        if not os.path.exists(input_file):
            raise ValueError(f"Input file {input_file} not found")
        field_in = pd.read_excel(input_file, header=None).values.astype(np.float32)  # [96, 96]
        if field_in.shape != (96, 96):
            raise ValueError(f"Input field {input_file} has incorrect shape {field_in.shape}, expected (96, 96)")

        # 读取输出应力场（mises_stress_output_<idx>.xlsx）
        output_file = os.path.join(data_dir, f"mises_stress_output_{idx}.xlsx")
        if not os.path.exists(output_file):
            raise ValueError(f"Output file {output_file} not found")
        field_out = pd.read_excel(output_file, header=None).values.astype(np.float32)  # [96, 96]
        if field_out.shape != (96, 96):
            raise ValueError(f"Output field {output_file} has incorrect shape {field_out.shape}, expected (96, 96)")

        # print(f"Processed: input={input_file}, output={output_file}")  # 调试信息
        return {
            'idx': idx,
            'field_in': field_in,
            'field_out': field_out
        }
    except Exception as e:
        print(f"Error processing sample {idx}: {str(e)}")
        return None

def convert_to_hdf5(data_dir, output_h5_file, use_parallel=True, num_workers=None):
    """
    将数据集转换为 HDF5 格式，并保存归一化参数（[0, 1] 区间）。

    Args:
        data_dir (str): 数据文件所在的目录
        output_h5_file (str): 输出的 HDF5 文件路径
        use_parallel (bool): 是否使用多进程并行处理
        num_workers (int): 并行进程数（None 则使用 CPU 核心数）
    """
    # 获取样本数量
    num_samples = 1000  # 固定为 1000 个样本
    sample_indices = list(range(num_samples))

    # 检查输入和输出文件
    for idx in sample_indices:
        input_file = os.path.join(data_dir, f"load_input_{idx}.xlsx")
        if not os.path.exists(input_file):
            raise ValueError(f"Input file {input_file} not found")
        output_file = os.path.join(data_dir, f"mises_stress_output_{idx}.xlsx")
        if not os.path.exists(output_file):
            raise ValueError(f"Output file {output_file} not found")

    # 收集所有数据
    all_data = []

    if use_parallel:
        if num_workers is None:
            num_workers = min(cpu_count(), 2)  # 限制最大进程数
        print(f"Using {num_workers} workers for parallel processing")
        with Pool(processes=num_workers) as pool:
            args = [(idx, data_dir) for idx in sample_indices]
            results = list(tqdm(pool.imap(process_sample, args), total=num_samples, desc="Processing samples"))
    else:
        results = []
        for idx in tqdm(sample_indices, desc="Processing samples"):
            result = process_sample((idx, data_dir))
            results.append(result)

    # 过滤无效结果
    results = [r for r in results if r is not None]
    if not results:
        raise ValueError("No valid data processed. Please check input files.")

    # 按索引排序
    results.sort(key=lambda x: x['idx'])

    # 收集用于归一化的数据
    all_field_in = []
    all_field_out = []

    for result in results:
        all_field_in.append(result['field_in'])
        all_field_out.append(result['field_out'])

    # 转换为 numpy 数组
    all_field_in = np.stack(all_field_in, axis=0)  # [N, 96, 96]
    all_field_out = np.stack(all_field_out, axis=0)  # [N, 96, 96]

    # 计算归一化参数
    field_in_min = np.min(all_field_in)
    field_in_max = np.max(all_field_in)
    field_out_min = np.min(all_field_out)
    field_out_max = np.max(all_field_out)

    # 保存到 HDF5
    with h5py.File(output_h5_file, 'w') as h5f:
        # 保存归一化参数
        h5f.create_dataset('field_in_min', data=field_in_min)
        h5f.create_dataset('field_in_max', data=field_in_max)
        h5f.create_dataset('field_out_min', data=field_out_min)
        h5f.create_dataset('field_out_max', data=field_out_max)

        # 保存每个样本的数据
        for result in tqdm(results, desc="Saving to HDF5"):
            idx = result['idx']
            grp = h5f.create_group(f'sample_{idx}')
            grp.create_dataset('field_in', data=result['field_in'])
            grp.create_dataset('field_out', data=result['field_out'])

    print(f"HDF5 file saved to {output_h5_file}")
    print(f"Total samples processed: {len(results)}")
    print(f"Normalization parameters saved: "
          f"field_in_min={field_in_min:.4f}, field_in_max={field_in_max:.4f}, "
          f"field_out_min={field_out_min:.4f}, field_out_max={field_out_max:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert dataset to HDF5 format")
    parser.add_argument('--data_dir', type=str, default=r"E:\%",
                        help="Directory containing data files")
    parser.add_argument('--output_h5_file', type=str, default="E:/%/preprocessed_data.h5",
                        help="Output HDF5 file path")
    parser.add_argument('--no_parallel', action='store_true',
                        help="Disable parallel processing")
    parser.add_argument('--num_workers', type=int, default=None,
                        help="Number of worker processes for parallel processing (default: CPU count)")

    args = parser.parse_args()

    # 确保输出目录存在
    os.makedirs(os.path.dirname(args.output_h5_file), exist_ok=True)

    # 运行转换
    convert_to_hdf5(
        data_dir=args.data_dir,
        output_h5_file=args.output_h5_file,
        use_parallel=not args.no_parallel,
        num_workers=args.num_workers
    )