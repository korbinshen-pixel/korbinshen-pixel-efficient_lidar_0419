"""双流中期融合训练脚本"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
import json

from config import Config
from models.efficientpose import EfficientPose
from datasets.pallet_dataset import PalletDataset, collate_fn
from losses.pose_loss import PoseLoss


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch):
    model.train()
    total_losses = {}

    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]')
    for batch_idx, batch in enumerate(pbar):
        images = batch['image'].to(device)   # [B,3,H,W]
        lidars = batch['lidar'].to(device)   # [B,1,H,W]

        predictions = model(images, lidars)

        targets = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
            if k not in ['image', 'lidar']
        }

        losses = criterion(predictions, targets)

        # 第一个 batch 的诊断
        if batch_idx == 0:
            from losses.pose_loss import compute_iou
            pred_bbox = predictions['bbox']
            gt_bbox = targets['bbox']
            iou = compute_iou(pred_bbox, gt_bbox)
            pos_mask = (iou > 0.5).float()
            neg_mask = (iou < 0.4).float()

            print(f"\n{'='*60}")
            print(f"【Anchor 分配诊断】")
            print(f"  Batch size: {images.shape[0]}")
            print(f"  Total anchors: {pred_bbox.shape[1]}")
            print(f"  正样本数: {pos_mask.sum().item():.0f} ({pos_mask.sum().item()/images.shape[0]:.1f}/图)")
            print(f"  负样本数: {neg_mask.sum().item():.0f} ({neg_mask.sum().item()/images.shape[0]:.1f}/图)")
            print(f"  最大 IoU: {iou.max().item():.4f}")
            print(f"  IoU > 0.5: {(iou > 0.5).sum().item()}")
            print(f"  IoU > 0.3: {(iou > 0.3).sum().item()}")
            print(f"  IoU > 0.1: {(iou > 0.1).sum().item()}")

            conf = predictions['class'].squeeze(-1)
            print(f"\n【置信度分布】")
            print(f"  均值: {conf.mean().item():.4f}  最大: {conf.max().item():.4f}  最小: {conf.min().item():.4f}")

            print(f"\n【双流输入检查】")
            print(f"  RGB shape:   {images.shape}")
            print(f"  LiDAR shape: {lidars.shape}")
            print(f"{'='*60}\n")

        optimizer.zero_grad()
        losses['total'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if torch.isnan(losses['total']) or torch.isinf(losses['total']):
            print(f"⚠️ Epoch {epoch} Batch {batch_idx}: loss 异常，跳过")
            optimizer.zero_grad()
            continue

        for key, val in losses.items():
            total_losses[key] = total_losses.get(key, 0) + val.item()

        pbar.set_postfix({'loss': losses['total'].item()})

    avg_losses = {k: v / len(dataloader) for k, v in total_losses.items()}
    return avg_losses


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    model.eval()
    total_losses = {}

    pbar = tqdm(dataloader, desc='         [Val]  ')
    for batch in pbar:
        images = batch['image'].to(device)
        lidars = batch['lidar'].to(device)

        predictions = model(images, lidars)

        targets = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
            if k not in ['image', 'lidar']
        }

        losses = criterion(predictions, targets)

        for key, val in losses.items():
            total_losses[key] = total_losses.get(key, 0) + val.item()

        pbar.set_postfix({'loss': losses['total'].item()})

    avg_losses = {k: v / len(dataloader) for k, v in total_losses.items()}
    return avg_losses


def print_losses(prefix, losses):
    parts = [f'{prefix}']
    for key, val in losses.items():
        parts.append(f'{key}={val:.4f}')
    print('  '.join(parts))


def main():
    config = Config()
    device = torch.device(config.device)

    Path(config.checkpoints_dir).mkdir(exist_ok=True)

    writer = SummaryWriter('runs/experiment')
    loss_history = {'train': [], 'val': []}

    train_dataset = PalletDataset(
        config.dataset_path,
        config.object_dir,
        'train',
        config=config
    )
    val_dataset = PalletDataset(
        config.dataset_path,
        config.object_dir,
        'test',
        config=config
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
        pin_memory=config.pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        collate_fn=collate_fn
    )

    # 双流模型：RGB 主干固定 3 通道，LiDAR 单独分支
    model = EfficientPose(
        phi=config.phi,
        num_classes=config.num_classes,
        pretrained=True,
        in_channels=3
    ).to(device)

    criterion = PoseLoss(config)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    best_val_loss = float('inf')

    for epoch in range(1, config.num_epochs + 1):
        train_losses = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        print_losses(f'Epoch {epoch} Train |', train_losses)

        val_losses = validate(
            model, val_loader, criterion, device
        )
        print_losses(f'Epoch {epoch} Val   |', val_losses)

        writer.add_scalar('Loss/train', train_losses['total'], epoch)
        writer.add_scalar('Loss/val', val_losses['total'], epoch)

        for key in train_losses:
            writer.add_scalar(f'Loss_detail/{key}_train', train_losses[key], epoch)
            writer.add_scalar(f'Loss_detail/{key}_val', val_losses.get(key, 0), epoch)

        loss_history['train'].append(train_losses)
        loss_history['val'].append(val_losses)
        with open('loss_history.json', 'w') as f:
            json.dump(loss_history, f, indent=2)

        if val_losses['total'] < best_val_loss:
            best_val_loss = val_losses['total']
            torch.save(
                model.state_dict(),
                f'{config.checkpoints_dir}/best_model_phi{config.phi}.pth'
            )
            print(f'✅ 保存最佳模型 (val_loss={best_val_loss:.4f})')

        print('-' * 80)

    writer.close()


if __name__ == '__main__':
    main()