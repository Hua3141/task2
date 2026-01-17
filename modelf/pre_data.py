# task_2/model/pre_data.py

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
import numpy as np

# ==================== 路径配置 ====================
CURRENT_DIR = Path(__file__).parent
DATA_DIR = CURRENT_DIR.parent / "data" / "train"

if not DATA_DIR.exists():
    raise FileNotFoundError(f"数据目录未找到: {DATA_DIR}")

# ==================== 预处理策略（只定义一次！）====================
train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(
        brightness=0.3,
        contrast=0.3,
        saturation=0.3,
        hue=0.1
    ),
    transforms.RandomAffine(
        degrees=0,
        translate=(0.15, 0.15),
        scale=(0.85, 1.15),
        shear=10
    ),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==================== 划分数据集 ====================
raw_dataset = datasets.ImageFolder(root=DATA_DIR, transform=None)
targets = raw_dataset.targets
indices = list(range(len(raw_dataset)))
train_indices, val_indices = train_test_split(
    indices,
    test_size=0.2,
    stratify=targets,
    random_state=42
)

# ✅ 现在用已定义好的 transform 创建 dataset
train_dataset = datasets.ImageFolder(root=DATA_DIR, transform=train_transform)
val_dataset = datasets.ImageFolder(root=DATA_DIR, transform=val_transform)

train_subset = Subset(train_dataset, train_indices)
val_subset = Subset(val_dataset, val_indices)

# ==================== DataLoader ====================
train_loader = DataLoader(
    train_subset, 
    batch_size=32, 
    shuffle=True, 
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_subset, 
    batch_size=32, 
    shuffle=False, 
    num_workers=0,
    pin_memory=True
)

# ==================== 类别映射 ====================
class_to_idx = train_dataset.class_to_idx
idx_to_class = {v: k for k, v in class_to_idx.items()}

# ==================== 调试信息 ====================
if __name__ == "__main__":
    print(f"✅ 数据集路径: {DATA_DIR}")
    print(f"📁 类别列表 ({len(class_to_idx)} 类): {list(class_to_idx.keys())}")
    print(f"📊 训练集大小: {len(train_subset)}")
    print(f"📊 验证集大小: {len(val_subset)}")
    
    from collections import Counter
    train_labels = [train_dataset.targets[i] for i in train_indices]
    val_labels = [val_dataset.targets[i] for i in val_indices]
    print("\n📈 训练集类别分布:")
    for cls, count in sorted(Counter(train_labels).items()):
        print(f"  {idx_to_class[cls]}: {count} 张")
    print("\n📈 验证集类别分布:")
    for cls, count in sorted(Counter(val_labels).items()):
        print(f"  {idx_to_class[cls]}: {count} 张")