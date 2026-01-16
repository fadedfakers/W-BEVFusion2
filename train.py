import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.config import BEVConfig as cfg
from data.dataset import BEVMultiTaskDataset
from models.detector import WBEVFusionNet
from utils.losses import WBEVLoss
from utils.logger import setup_logger

def train():
    # 日志初始化
    logger = setup_logger('./logs')
    logger.info("="*60)
    logger.info("🚀 W-BEVFusion Training Started")
    logger.info("="*60)
    
    # 打印关键配置
    logger.info(f"Loaded Config: Grid={cfg.GRID_W}x{cfg.GRID_H}, Batch={cfg.BATCH_SIZE}, Warmup={getattr(cfg, 'WARMUP_EPOCHS', 'N/A')}")
    
    # 数据加载
    dataset = BEVMultiTaskDataset(data_root='/root/autodl-tmp/FOD/data', split='train')
    dataloader = DataLoader(
        dataset, 
        batch_size=cfg.BATCH_SIZE, 
        shuffle=True, 
        collate_fn=dataset.collate_fn, 
        num_workers=4
    )
    
    # 模型、损失、优化器
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = WBEVFusionNet().to(device)
    criterion = WBEVLoss().to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LEARNING_RATE)
    
    # 学习率调度器（带 Warmup）
    def lr_lambda(epoch):
        warmup = getattr(cfg, 'WARMUP_EPOCHS', 10)
        if epoch < warmup:
            return (epoch + 1) / warmup
        return 0.1 ** (epoch // 30)
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # 自动创建检查点目录
    ckpt_dir = './checkpoints'
    os.makedirs(ckpt_dir, exist_ok=True)
    
    scaler = torch.amp.GradScaler('cuda')
    
    # ===================== 训练循环 =====================
    for epoch in range(getattr(cfg, 'NUM_EPOCHS', 50)):
        model.train()
        optimizer.zero_grad()
        
        # 使用 tqdm 包装 dataloader 以显示实时进度条
        pbar = tqdm(enumerate(dataloader), total=len(dataloader), 
                    desc=f"Epoch {epoch+1}/{getattr(cfg, 'NUM_EPOCHS', 50)}", 
                    ncols=140, leave=True)
        
        # Epoch 统计
        epoch_stats = {'loss': 0, 'cls': 0, 'seg': 0, 'reg': 0, 'off': 0}
        log_interval = 10  # 每 10 个 batch 详细记录一次
        
        for i, (images, points, targets) in pbar:
            images = images.to(device)
            points = [p.to(device) for p in points]
            
            # 前向传播
            with torch.amp.autocast('cuda'):
                preds = model(images, points)
                loss_dict = criterion(preds, targets)
                loss = loss_dict['loss'] / cfg.GRAD_ACCUM
            
            scaler.scale(loss).backward()
            
            # ========== 训练看板：收集监控指标 ==========
            # 1. 梯度范数（初始化）
            grad_norm = 0.0
            
            # 2. 分类预测均值（监测模型是否在学习）
            #    正常：0.02-0.05（背景主导）；异常：卡在 0.5（未学习）
            with torch.no_grad():
                cls_pred_mean = torch.sigmoid(preds['cls_pred']).mean().item()
            
            # 3. 正样本数量（防止 Silent Bug - 全黑的 GT）
            num_pos = sum((t['hm'].max(dim=0)[0] > 0.1).sum().item() for t in targets)
            
            # 4. 累积损失统计
            epoch_stats['loss'] += loss_dict['loss'].item()
            epoch_stats['cls'] += loss_dict['l_cls'].item()
            epoch_stats['seg'] += loss_dict['l_seg'].item()
            epoch_stats['reg'] += loss_dict['l_reg'].item()
            epoch_stats['off'] += loss_dict['l_off'].item()
            
            # 达到累加步数后更新权重
            if (i + 1) % cfg.GRAD_ACCUM == 0 or (i + 1) == len(dataloader):
                scaler.unscale_(optimizer)
                
                # 计算梯度范数（监测梯度爆炸/消失）
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float('inf'))
                grad_norm = grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm
                
                # 检查梯度有效性
                valid_gradients = True
                for param in model.parameters():
                    if param.grad is not None:
                        if not torch.isfinite(param.grad).all():
                            valid_gradients = False
                            break
                
                if valid_gradients:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    logger.warning(f"⚠️ Skip batch {i} due to non-finite gradients.")
                    optimizer.zero_grad()
                    scaler.update()
                
                optimizer.zero_grad()
            
            # ========== 更新进度条显示（简洁版）==========
            pbar.set_postfix({
                'L': f"{loss_dict['loss']:.3f}",
                'Cls': f"{loss_dict['l_cls']:.3f}",
                'Seg': f"{loss_dict['l_seg']:.3f}",
                'Reg': f"{loss_dict['l_reg']:.3f}",
                'Pos': num_pos,
                'PMean': f"{cls_pred_mean:.3f}",
                'Grad': f"{grad_norm:.1f}" if grad_norm > 0 else "-"
            })
            
            # ========== 详细日志记录（每 N 个 batch）==========
            if i % log_interval == 0:
                logger.info(
                    f"Epoch {epoch+1}/{getattr(cfg, 'NUM_EPOCHS', 50)} [{i}/{len(dataloader)}] | "
                    f"Loss: {loss_dict['loss']:.4f} "
                    f"(Cls: {loss_dict['l_cls']:.4f} | Seg: {loss_dict['l_seg']:.4f} | "
                    f"Reg: {loss_dict['l_reg']:.4f} | Off: {loss_dict['l_off']:.4f}) | "
                    f"Grad: {grad_norm:.2f} | Pos: {num_pos} | Pred_Mean: {cls_pred_mean:.4f}"
                )
        
        # ========== Epoch 结束统计 ==========
        pbar.close()
        n_batches = len(dataloader)
        logger.info(
            f"📊 Epoch {epoch+1} Summary | "
            f"Avg Loss: {epoch_stats['loss']/n_batches:.4f} | "
            f"Cls: {epoch_stats['cls']/n_batches:.4f} | "
            f"Seg: {epoch_stats['seg']/n_batches:.4f} | "
            f"Reg: {epoch_stats['reg']/n_batches:.4f} | "
            f"Off: {epoch_stats['off']/n_batches:.4f}"
        )
        
        # 每个 Epoch 结束后更新学习率
        scheduler.step()
        
        # 保存检查点
        if (epoch + 1) % 5 == 0 or epoch == 0:
            torch.save(model.state_dict(), os.path.join(ckpt_dir, f'model_e{epoch+1}.pth'))
            logger.info(f"💾 Checkpoint saved: model_e{epoch+1}.pth")

if __name__ == "__main__":
    train()
