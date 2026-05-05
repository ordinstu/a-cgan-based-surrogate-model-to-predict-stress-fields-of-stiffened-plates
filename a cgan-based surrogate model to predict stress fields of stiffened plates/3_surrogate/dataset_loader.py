import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import h5py

# 数据集类
class FieldDataset(Dataset):
    def __init__(self, h5_file):
        # 打开HDF5文件并保持打开状态
        self.h5_file = h5py.File(h5_file, 'r')
        # 获取样本列表并显示进度
        self.sample_list = []
        for k in tqdm(self.h5_file.keys(), desc="Loading sample list"):
            if k.startswith('sample_'):
                self.sample_list.append(k)
        self.sample_list.sort(key=lambda x: int(x.split('_')[-1]))
        # 读取归一化参数
        self.field_in_min = torch.tensor(self.h5_file['field_in_min'][()], dtype=torch.float32)
        self.field_in_max = torch.tensor(self.h5_file['field_in_max'][()], dtype=torch.float32)
        self.field_out_min = torch.tensor(self.h5_file['field_out_min'][()], dtype=torch.float32)
        self.field_out_max = torch.tensor(self.h5_file['field_out_max'][()], dtype=torch.float32)

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        sample = self.sample_list[idx]
        # 按需从HDF5文件加载数据
        grp = self.h5_file[sample]
        field_in = torch.tensor(grp['field_in'][:], dtype=torch.float32)  # [96, 96]
        field_out = torch.tensor(grp['field_out'][:], dtype=torch.float32)  # [96, 96]
        # 应用 [0, 1] 归一化
        field_in = (field_in - self.field_in_min) / (self.field_in_max - self.field_in_min + 1e-8)
        field_out = (field_out - self.field_out_min) / (self.field_out_max - self.field_out_min + 1e-8)
        return field_in, field_out

    def __del__(self):
        # 确保在对象销毁时关闭HDF5文件
        self.h5_file.close()

# 划分训练集和测试集
def split_dataset(dataset, test_size=0.2, random_state=42):
    indices = list(range(len(dataset)))
    train_indices, test_indices = train_test_split(
        indices, test_size=test_size, random_state=random_state
    )
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    test_dataset = torch.utils.data.Subset(dataset, test_indices)
    return train_dataset, test_dataset

# 示例用法
if __name__ == "__main__":
    # HDF5 文件路径
    h5_file = "E:/%/preprocessed_data.h5"

    # 初始化数据集
    dataset = FieldDataset(h5_file)

    # 划分训练集、验证集和测试集
    train_dataset, test_dataset = split_dataset(dataset, test_size=0.2, random_state=42)  # 8：2；7：3
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")

    # 创建 DataLoader
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)

    # 测试加载一个 batch
    for batch in train_loader:
        field_in, field_out = batch
        print("\nBatch shapes:")
        print(f"field_in: {field_in.shape}")  # [batch_size, 96, 96]
        print(f"field_out: {field_out.shape}")  # [batch_size, 96, 96]
        # 检查归一化范围
        print(f"field_in range: [{field_in.min():.4f}, {field_in.max():.4f}]")
        print(f"field_out range: [{field_out.min():.4f}, {field_out.max():.4f}]")
        break