# task_2/train.py

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from modelf.model_cnn import ImageClassifier
from modelf.pre_data import train_subset, val_subset, class_to_idx  # 修改导入

# ==================== DenseNet 训练配置 ====================
CONFIG = {
    "num_epochs": 40,
    "learning_rate": 1e-4,      # DenseNet 可以使用稍高的学习率
    "batch_size": 32,
    "weight_decay": 1e-4,
    "backbone": "densenet121",  # 改为 DenseNet
    "save_dir": "checkpoints",
    "save_best_only": True,
    "early_stopping_patience": 7,
}

# DenseNet 特定配置
DENSENET_CONFIGS = {
    "densenet121": {"learning_rate": 1e-4, "batch_size": 32},
    "densenet169": {"learning_rate": 8e-5, "batch_size": 16},
    "densenet201": {"learning_rate": 6e-5, "batch_size": 16},
    "densenet161": {"learning_rate": 5e-5, "batch_size": 8},
}

def create_data_loaders(batch_size=32):
    """创建数据加载器"""
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True  # 加速数据传到GPU
    )
    
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    return train_loader, val_loader

def train_model():
    device = ImageClassifier.get_device()
    print(f"🚀 使用设备: {device}")

    os.makedirs(CONFIG["save_dir"], exist_ok=True)

    # 根据选择的 backbone 调整配置
    backbone = CONFIG["backbone"]
    if backbone in DENSENET_CONFIGS:
        config = DENSENET_CONFIGS[backbone]
        CONFIG["learning_rate"] = config["learning_rate"]
        CONFIG["batch_size"] = config["batch_size"]
    
    print(f"📊 训练配置:")
    print(f"  Backbone: {backbone}")
    print(f"  学习率: {CONFIG['learning_rate']}")
    print(f"  批次大小: {CONFIG['batch_size']}")
    print(f"  类别数: {len(class_to_idx)}")

    # 创建数据加载器
    train_loader, val_loader = create_data_loaders(CONFIG["batch_size"])

    num_classes = len(class_to_idx)
    model = ImageClassifier(
        num_classes=num_classes,
        backbone=CONFIG["backbone"],
        pretrained=True
    ).to(device)

    # ===== DenseNet 训练策略 =====
    print(f"🔓 训练 {CONFIG['backbone']} 所有层参数")
    
    # 调试：打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✅ 总参数量: {total_params:,}")
    print(f"✅ 可训练参数: {trainable_params:,}")

    # 损失函数
    criterion = nn.CrossEntropyLoss()

    # 优化器：AdamW 适合 DenseNet
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=CONFIG["learning_rate"], 
        weight_decay=CONFIG["weight_decay"]
    )

    # 学习率调度器：CosineAnnealingLR 更适合 DenseNet
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=CONFIG["num_epochs"],
        eta_min=CONFIG["learning_rate"] * 0.01  # 最低学习率为初始的1%
    )

    # 早停配置
    best_val_acc = 0.0
    patience_counter = 0

    # 保存训练配置和类别映射
    config_save_path = os.path.join(CONFIG["save_dir"], "training_config.json")
    with open(config_save_path, "w", encoding="utf-8") as f:
        json.dump(CONFIG, f, ensure_ascii=False, indent=2)
    
    class_map_path = os.path.join(CONFIG["save_dir"], "class_to_idx.json")
    with open(class_map_path, "w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 配置和类别映射已保存")

    # 训练日志
    training_log = {
        'train_loss': [],
        'train_acc': [],
        'val_acc': [],
        'learning_rates': []
    }

    print(f"\n🎯 开始训练 {CONFIG['backbone']}...")
    
    for epoch in range(CONFIG["num_epochs"]):
        print(f"\nEpoch {epoch+1}/{CONFIG['num_epochs']}")

        # 训练阶段
        model.train()
        train_loss = 0.0
        correct_train = 0
        total_train = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            
            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total_train += targets.size(0)
            correct_train += predicted.eq(targets).sum().item()

            # 每10个batch打印一次进度
            if batch_idx % 10 == 0:
                current_lr = optimizer.param_groups[0]['lr']
                print(f"  Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}, LR: {current_lr:.2e}")

        # 更新学习率
        scheduler.step()

        # 计算本epoch指标
        train_acc = 100. * correct_train / total_train
        avg_train_loss = train_loss / len(train_loader)
        current_lr = optimizer.param_groups[0]['lr']

        # 验证阶段
        model.eval()
        correct_val = 0
        total_val = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                total_val += targets.size(0)
                correct_val += predicted.eq(targets).sum().item()

        val_acc = 100. * correct_val / total_val

        # 记录日志
        training_log['train_loss'].append(avg_train_loss)
        training_log['train_acc'].append(train_acc)
        training_log['val_acc'].append(val_acc)
        training_log['learning_rates'].append(current_lr)

        print(f"  Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Acc: {val_acc:.2f}% | LR: {current_lr:.2e}")

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            model_path = os.path.join(CONFIG["save_dir"], f"best_{CONFIG['backbone']}.pth")
            model.save(model_path)
            
            # 保存训练日志
            log_path = os.path.join(CONFIG["save_dir"], "training_log.json")
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(training_log, f, ensure_ascii=False, indent=2)
            
            print(f"    🎯 保存最佳模型 (Acc: {val_acc:.2f}%)")
        else:
            patience_counter += 1
            if patience_counter >= CONFIG["early_stopping_patience"]:
                print("⏹ 早停触发")
                break

    print(f"\n🎉 训练完成!")
    print(f"🎯 最佳验证准确率: {best_val_acc:.2f}%")
    print(f"💾 模型保存在: {CONFIG['save_dir']}")

if __name__ == "__main__":
    train_model()