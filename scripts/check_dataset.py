import os
import sys
import torch
import numpy as np
import cv2

# 路径 hack
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from configs.config import BEVConfig as cfg
from data.dataset import BEVMultiTaskDataset

def check_dataset():
    print("🔬 Checking Dataset Integrity...")
    dataset = BEVMultiTaskDataset(split='train')
    
    print(f"📂 Dataset Size: {len(dataset)}")
    
    # 取一个样本进行检查
    img, points, targets = dataset[0]
    
    # --- 1. 基础形状检查 ---
    print("\n[1] Shape Check:")
    print(f"  - Image: {img.shape} (Expected: 3, 720, 1280)")
    print(f"  - Points: {points.shape} (N, 4)")
    print(f"  - Heatmap: {targets['hm'].shape} (C, 512, 1024)")
    print(f"  - Reg: {targets['reg'].shape} (2, 512, 1024)")
    print(f"  - WH: {targets['wh'].shape} (2, 512, 1024)")
    
    # --- 2. 数值范围检查 (关键！) ---
    print("\n[2] Value Range Check:")
    
    # 检查 Heatmap
    hm_max = targets['hm'].max().item()
    hm_min = targets['hm'].min().item()
    print(f"  - Heatmap Range: [{hm_min:.4f}, {hm_max:.4f}]")
    if hm_max > 1.0001:
        print("    ❌ ERROR: Heatmap > 1.0! Check gaussian generation.")
    elif hm_max < 0.99:
        print("    ⚠️ WARNING: Heatmap max < 1.0. Maybe no objects in this sample?")
    else:
        print("    ✅ Heatmap normalized correctly.")
        
    # 检查 Regression Offset
    # reg 应该是 grid 内部偏移，范围应在 [-1, 1] 或 [0, 1] 之间
    mask = targets['hm'].max(dim=0)[0] > 0.1 # 只看有物体的地方
    if mask.sum() > 0:
        reg_vals = targets['reg'][:, mask].permute(1, 0) # [N, 2]
        reg_max = reg_vals.abs().max().item()
        print(f"  - Reg Offset Max (at object pos): {reg_max:.4f}")
        if reg_max > 1.5:
            print("    ❌ ERROR: Reg offset too large! Unit mismatch likely.")
        else:
            print("    ✅ Reg offset in valid range.")
            
        # 检查 WH (尺寸) - 最容易出错的地方！
        # wh 是 log(size)
        wh_vals = targets['wh'][:, mask].permute(1, 0)
        wh_exp = torch.exp(wh_vals) # 还原回线性尺寸
        
        print(f"  - Object Sizes (Recovered):")
        for i in range(min(5, len(wh_exp))):
            w, l = wh_exp[i].tolist()
            print(f"    Object {i}: W={w:.2f}, L={l:.2f} (Grid Units)")
            
            # 逻辑判断：如果是 Grid 单位，车大概 2x4 米 = 20x40 单位 (0.1 voxel)
            # 如果是米，车大概 2x4
            if w < 5.0 and l < 5.0:
                print("      ⚠️ SUSPICIOUS: Size is very small (< 5). Is this in Meters?")
                print("      👉 Expectation: Should be in Grid Units (e.g. > 10 for cars).")
            elif w > 500 or l > 500:
                print("      ⚠️ SUSPICIOUS: Size is huge (> 500). Outliers?")
            else:
                print("      ✅ Size looks like reasonable Grid Units.")
    else:
        print("  ⚠️ No objects in this sample to check Reg/WH.")

    # --- 3. 轨道掩膜检查 ---
    print("\n[3] Rail Mask Check:")
    rail_mask = targets['mask'][0] # [512, 1024]
    rail_pixels = (rail_mask > 0.1).sum().item()
    rail_ratio = rail_pixels / (rail_mask.shape[0] * rail_mask.shape[1])
    print(f"  - Rail Pixels: {rail_pixels}")
    print(f"  - Rail Ratio: {rail_ratio:.2%}")
    
    if rail_ratio < 0.001:
        print("  ❌ ERROR: Rail mask almost empty! 'fillPoly' vs 'polylines' issue?")
    elif rail_ratio > 0.5:
        print("  ⚠️ WARNING: Rail mask covers > 50% of image. Check logic.")
    else:
        print("  ✅ Rail mask looks normal.")

    print("\nDone.")

if __name__ == "__main__":
    check_dataset()