import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class WBEVLoss(nn.Module):
    def __init__(self, alpha=2, beta=4):
        super().__init__()
        self.alpha, self.beta = alpha, beta
        self.register_buffer('iou_mean', torch.tensor(0.5))

    def focal_loss(self, pred, gt):
        """
        修复版 Focal Loss (Standard CenterNet Normalization)
        核心修复：统一使用 num_pos 进行归一化，解决背景惩罚过轻导致的置信度爆炸问题。
        """
        # Step 1: 强制转换为 float32 并限制范围
        pred = pred.float()
        gt = gt.float()
        pred = torch.sigmoid(pred).clamp(min=1e-6, max=1-1e-6)
        
        # 定义正负样本掩码
        pos_mask = gt.ge(0.99).float()
        neg_mask = gt.lt(0.99).float()
        
        num_pos = pos_mask.sum()
        
        # Step 2: 计算正样本损失 Sum
        if num_pos > 0:
            pos_weight = torch.pow(1 - pred, self.alpha)
            pos_loss = -torch.log(pred) * pos_weight * pos_mask
            pos_loss_sum = pos_loss.sum()
        else:
            pos_loss_sum = torch.tensor(0.0, device=pred.device)
        
        # Step 3: 计算负样本损失 Sum (注意：这里只计算 Sum，不单独除以 num_neg)
        neg_weight = torch.pow(pred, self.alpha) * torch.pow(1 - gt, self.beta)
        neg_loss = -torch.log(1 - pred) * neg_weight * neg_mask
        neg_loss_sum = neg_loss.sum()
        
        # Step 4: 统一归一化 (关键修复!)
        # 按照 CenterNet 标准，总 Loss 除以正样本数量
        if num_pos > 0:
            # 移除 0.25 系数，恢复标准权重，让背景抑制力度回归正常
            total_loss = (pos_loss_sum + neg_loss_sum) / num_pos
        else:
            # 如果没有正样本，则由负样本损失主导 (通常除以 1 或者一个常数，这里保持 sum 即可强力抑制背景)
            total_loss = neg_loss_sum
        
        # Step 5: 安全检查
        if not torch.isfinite(total_loss):
            print(f"\n❌ [CRITICAL] Focal Loss Explosion!")
            print(f"   - Pos Sum: {pos_loss_sum.item()}")
            print(f"   - Neg Sum: {neg_loss_sum.item()}")
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        
        return total_loss

    def wiou_v3_loss(self, pred_boxes, gt_boxes, iou):
        """
        WIoU v3 Loss with extreme numerical stability.
        """
        # 保持原有的数值稳定保护
        dist = torch.pow(pred_boxes[:, :2] - gt_boxes[:, :2], 2).sum(dim=1).clamp(max=1e5)
        r_wiou = torch.exp(torch.clamp(dist / 10000.0, max=5.0))
        
        beta = (1.0 - iou.detach()) / (1.0 - self.iou_mean + 1e-6)
        beta = torch.clamp(beta, min=0.1, max=3.0)
        non_monotonic_factor = beta / (1.9 * torch.pow(3.0, beta - 1.9) + 1e-6)
        non_monotonic_factor = non_monotonic_factor.clamp(max=10.0)
        
        if self.training:
            self.iou_mean = 0.9 * self.iou_mean + 0.1 * iou.detach().mean()
        
        loss = (non_monotonic_factor * r_wiou * (1.0 - iou)).mean()
        return loss.clamp(max=10.0)

    def forward(self, preds, targets):
        device = preds['cls_pred'].device
        hm_gt = torch.stack([t['hm'] for t in targets]).to(device)
        reg_gt = torch.stack([t['reg'] for t in targets]).to(device)
        wh_gt = torch.stack([t['wh'] for t in targets]).to(device)
        mask_gt = torch.stack([t['mask'] for t in targets]).to(device)

        # 计算分类损失 (已修复归一化)
        l_cls = self.focal_loss(preds['cls_pred'], hm_gt)
        
        mask = (hm_gt.max(dim=1, keepdim=True)[0] > 0.99).float()
        pos_mask = mask.bool().squeeze(1)
        
        if pos_mask.any():
            B, _, H, W = hm_gt.shape
            grid_y, grid_x = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
            p_dxdy_all = preds['box_pred'][:, :2].permute(0, 2, 3, 1)
            p_wh_all = torch.exp(torch.clamp(preds['box_pred'][:, 3:5], max=5.0)).permute(0, 2, 3, 1)
            g_reg_all = reg_gt.permute(0, 2, 3, 1)
            g_wh_all = torch.exp(torch.clamp(wh_gt, max=5.0)).permute(0, 2, 3, 1)
            p_dxdy, p_wh = p_dxdy_all[pos_mask], p_wh_all[pos_mask]
            g_reg, g_wh = g_reg_all[pos_mask], g_wh_all[pos_mask]
            curr_grid_x, curr_grid_y = grid_x.expand(B, -1, -1)[pos_mask], grid_y.expand(B, -1, -1)[pos_mask]
            p_boxes = torch.stack([curr_grid_x + p_dxdy[:, 0], curr_grid_y + p_dxdy[:, 1], p_wh[:, 0], p_wh[:, 1]], dim=1)
            g_boxes = torch.stack([curr_grid_x + g_reg[:, 0], curr_grid_y + g_reg[:, 1], g_wh[:, 0], g_wh[:, 1]], dim=1)
            
            inter = (torch.min(p_boxes[:, 0]+p_boxes[:, 2]/2, g_boxes[:, 0]+g_boxes[:, 2]/2) - 
                     torch.max(p_boxes[:, 0]-p_boxes[:, 2]/2, g_boxes[:, 0]-g_boxes[:, 2]/2)).clamp(0) * \
                    (torch.min(p_boxes[:, 1]+p_boxes[:, 3]/2, g_boxes[:, 1]+g_boxes[:, 3]/2) - 
                     torch.max(p_boxes[:, 1]-p_boxes[:, 3]/2, g_boxes[:, 1]-g_boxes[:, 3]/2)).clamp(0)
            union = p_boxes[:, 2]*p_boxes[:, 3] + g_boxes[:, 2]*g_boxes[:, 3] - inter + 1e-6
            iou = inter / union
            l_reg = self.wiou_v3_loss(p_boxes, g_boxes, iou)
            l_off = F.l1_loss(p_dxdy, g_reg)
        else:
            l_reg = torch.tensor(0.0, device=device)
            l_off = torch.tensor(0.0, device=device)

        l_seg = F.binary_cross_entropy_with_logits(preds['mask_pred'], mask_gt)
        
        # 确保所有损失分量非负
        l_cls = torch.abs(l_cls)
        l_reg = torch.abs(l_reg)
        l_off = torch.abs(l_off)
        l_seg = torch.abs(l_seg)
        
        # 调整权重: 
        # Cls Loss 现在数值会变大 (因为不再除以50万)，所以权重不需要给太高，1.0 即可
        total_loss = l_cls * 1.0 + l_reg * 1.0 + l_off * 0.5 + l_seg * 2.0
        
        if not torch.isfinite(total_loss):
            safe_loss = (preds['cls_pred'].sum() + preds['box_pred'].sum()) * 0.0
            return {'loss': safe_loss, 'l_cls': l_cls, 'l_reg': l_reg, 'l_off': l_off, 'l_seg': l_seg}
        
        return {'loss': total_loss, 'l_cls': l_cls, 'l_reg': l_reg, 'l_off': l_off, 'l_seg': l_seg}