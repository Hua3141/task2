# task_1/test.py

import os
import json
import torch
from torchvision import transforms
from PIL import Image
import pandas as pd
from pathlib import Path
from modelf.model_cnn import ImageClassifier

# ==================== 配置 ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_DIR = "checkpoints"
MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pth")
CLASS_MAP_PATH = os.path.join(CHECKPOINT_DIR, "class_to_idx.json")
TEST_DATA_DIR = "data/test"
OUTPUT_CSV = "predictions.csv"

IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

def load_model_with_correct_backbone():
    """自动检测并加载正确的模型结构"""
    # 加载类别映射
    with open(CLASS_MAP_PATH, "r", encoding="utf-8") as f:
        class_to_idx = json.load(f)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    num_classes = len(class_to_idx)

    print(f"🔍 共 {num_classes} 个类别")

    # 尝试从训练配置中获取 backbone 信息
    config_path = os.path.join(CHECKPOINT_DIR, "training_config.json")
    backbone = "densenet121"  # 默认值
    
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
            backbone = config.get("backbone", "densenet121")
        print(f"✅ 从配置文件中检测到 backbone: {backbone}")
    else:
        print(f"⚠️ 未找到训练配置，尝试自动检测 backbone...")
        # 尝试自动检测模型类型
        backbone = auto_detect_backbone(MODEL_PATH, num_classes)
    
    # 创建模型
    model = ImageClassifier(num_classes=num_classes, backbone=backbone, pretrained=False)
    
    # 加载权重（使用非严格模式）
    try:
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(state_dict, strict=False)
        print("✅ 模型权重加载成功（非严格模式）")
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        # 尝试兼容性加载
        model = load_model_compatibly(model, MODEL_PATH, DEVICE)
    
    model.to(DEVICE)
    model.eval()
    return model, idx_to_class

def auto_detect_backbone(model_path, num_classes):
    """自动检测模型类型"""
    try:
        state_dict = torch.load(model_path, map_location='cpu', weights_only=False)
        
        # 检查权重键名来判断模型类型
        all_keys = list(state_dict.keys())
        
        if any('features.denseblock' in key for key in all_keys):
            print("🔍 检测到 DenseNet 结构")
            # 进一步判断具体类型
            if any('denseblock4.denselayer16' in key for key in all_keys):
                return "densenet161"
            elif any('denseblock4.denselayer12' in key for key in all_keys):
                return "densenet169" 
            elif any('denseblock4.denselayer6' in key for key in all_keys):
                return "densenet201"
            else:
                return "densenet121"
        elif any('layer1.0' in key for key in all_keys):
            print("🔍 检测到 ResNet 结构")
            if any('layer4.2' in key for key in all_keys):
                return "resnet34"
            else:
                return "resnet18"
        else:
            print("⚠️ 无法自动检测模型类型，使用默认值 densenet121")
            return "densenet121"
            
    except Exception as e:
        print(f"⚠️ 自动检测失败: {e}，使用默认值 densenet121")
        return "densenet121"

def load_model_compatibly(model, model_path, device):
    """兼容性加载模型权重"""
    print("🔄 尝试兼容性加载...")
    
    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=False)
        model_state_dict = model.state_dict()
        
        # 筛选匹配的权重
        matched_weights = {}
        for key, value in state_dict.items():
            # 尝试匹配不同的键名格式
            if key in model_state_dict and model_state_dict[key].shape == value.shape:
                matched_weights[key] = value
            else:
                # 尝试转换键名（ResNet <-> DenseNet）
                converted_key = convert_key_name(key)
                if converted_key in model_state_dict and model_state_dict[converted_key].shape == value.shape:
                    matched_weights[converted_key] = value
        
        # 加载匹配的权重
        model_state_dict.update(matched_weights)
        model.load_state_dict(model_state_dict, strict=False)
        print(f"✅ 兼容性加载完成，匹配了 {len(matched_weights)} 个参数")
        
    except Exception as e:
        print(f"❌ 兼容性加载失败: {e}")
    
    return model

def convert_key_name(key):
    """转换键名格式"""
    # DenseNet 转 ResNet 格式（示例）
    if 'features.' in key:
        return key.replace('features.', 'backbone.')
    elif 'classifier.' in key:
        return key.replace('classifier.', 'backbone.fc.')
    return key

def get_simple_transform():
    """简单的预处理（避免复杂的 TTA）"""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def main():
    print("🚀 开始测试预测...")
    
    # 检查测试目录
    test_dir = Path(TEST_DATA_DIR)
    if not test_dir.exists():
        raise FileNotFoundError(f"测试目录不存在: {test_dir}")
    
    # 获取测试图像
    image_files = [f for f in test_dir.iterdir() if f.suffix.lower() in IMG_EXTENSIONS]
    image_files.sort()
    
    if not image_files:
        raise ValueError(f"在 {test_dir} 中未找到图像文件！")
    
    print(f"📊 找到 {len(image_files)} 张测试图像")
    
    # 加载模型
    model, idx_to_class = load_model_with_correct_backbone()
    transform = get_simple_transform()
    
    # 预测
    results = []
    success_count = 0
    
    print(f"\n🎯 开始预测...")
    with torch.no_grad():
        for i, img_path in enumerate(image_files):
            try:
                image = Image.open(img_path).convert("RGB")
                input_tensor = transform(image).unsqueeze(0).to(DEVICE)
                
                outputs = model(input_tensor)
                probs = torch.softmax(outputs, dim=1)
                pred_idx = torch.argmax(probs, dim=1).item()
                pred_class = idx_to_class[pred_idx]
                
                results.append({"ID": img_path.name, "Category": pred_class})
                success_count += 1
                print(f"✅ [{i+1}/{len(image_files)}] {img_path.name} → {pred_class}")
                
            except Exception as e:
                print(f"❌ [{i+1}/{len(image_files)}] {img_path.name} → 错误: {e}")
                results.append({"ID": img_path.name, "Category": ""})
    
    # 保存结果
    df = pd.DataFrame(results, columns=["ID", "Category"])
    df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8')
    
    print(f"\n🎉 预测完成！成功率: {success_count}/{len(image_files)}")
    print(f"💾 结果保存至: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()