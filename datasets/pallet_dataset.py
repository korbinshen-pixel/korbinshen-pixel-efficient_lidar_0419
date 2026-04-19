"""
Pallet Dataset for EfficientPose Training
支持 RGB + LaserScan(BEV) 双流输入
修复：
- LaserScan .npy / dict / object array / 2D ranges 兼容
- 避免 np.isfinite(r) 对数组触发 ambiguous truth value 错误
"""

import cv2
import yaml
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset
from config import Config


def laserscan_to_bev(scan_data,
                     grid_size: int = 256,
                     resolution: float = 0.03,
                     range_max: float = 8.0) -> np.ndarray:
    """
    LaserScan -> BEV 距离图

    支持输入：
    1) dict:
       {
         'ranges': ...,
         'angle_min': ...,
         'angle_increment': ...,
         'range_min': ...,
         'range_max': ...
       }
    2) np.ndarray(ndim=0)，内部是 dict/object
    3) 普通 ndarray/list，只包含 ranges

    返回：
        bev: [grid_size, grid_size], float32, 范围 [0,1]
             0 表示无点，>0 表示该格子的最近距离（归一化）
    """
    bev = np.zeros((grid_size, grid_size), dtype=np.float32)
    center = grid_size // 2

    # ---------- 解包 object array ----------
    if isinstance(scan_data, np.ndarray) and scan_data.ndim == 0:
        try:
            scan_data = scan_data.item()
        except Exception:
            pass

    # ---------- 提取 ranges / angle ----------
    if isinstance(scan_data, dict):
        ranges = scan_data.get('ranges', [])
        angle_min = float(scan_data.get('angle_min', -np.pi))
        angle_increment = float(
            scan_data.get('angle_increment', 2 * np.pi / max(len(ranges), 1))
        )
    else:
        ranges = scan_data
        angle_min = -np.pi
        angle_increment = 2 * np.pi / max(len(ranges), 1)

    # ---------- 强制转成 float32 一维 ----------
    try:
        ranges = np.asarray(ranges, dtype=np.float32)
    except Exception:
        ranges = np.array(ranges, dtype=np.float32)

    ranges = np.squeeze(ranges)

    if ranges.ndim == 0:
        ranges = ranges.reshape(1)
    elif ranges.ndim > 1:
        ranges = ranges.reshape(-1)

    if ranges.size == 0:
        return bev

    # ---------- 向量化过滤有效值 ----------
    valid_mask = np.isfinite(ranges) & (ranges > 0.05) & (ranges <= range_max)
    valid_indices = np.where(valid_mask)[0]

    if valid_indices.size == 0:
        return bev

    # ---------- 投影到 BEV ----------
    for i in valid_indices:
        r = float(ranges[i])
        angle = angle_min + i * angle_increment

        # LaserScan 坐标系：x 前方，y 左方
        x = r * np.cos(angle)
        y = r * np.sin(angle)

        # 映射到图像网格
        gx = int(center - y / resolution)
        gy = int(center - x / resolution)

        if 0 <= gx < grid_size and 0 <= gy < grid_size:
            norm_r = r / range_max
            old_val = bev[gy, gx]
            if old_val == 0.0 or norm_r < old_val:
                bev[gy, gx] = norm_r

    return bev


class PalletDataset(Dataset):
    """托盘数据集 - Linemod 格式，支持 RGB + LiDAR(BEV) 双流输入"""

    def __init__(self, dataset_path, object_dir='01', split='train',
                 transform=None, config=None):
        self.dataset_path = Path(dataset_path).expanduser()
        self.data_dir = self.dataset_path / object_dir
        self.split = split
        self.transform = transform
        self.config = config

        print(f"正在加载数据集: {self.data_dir}")

        split_file = self.data_dir / f'{split}.txt'
        if not split_file.exists():
            raise FileNotFoundError(f"找不到 {split_file}")

        with open(split_file, 'r') as f:
            self.image_ids = [line.strip() for line in f if line.strip()]

        with open(self.data_dir / 'gt.yml', 'r') as f:
            self.gt_dict = yaml.safe_load(f)
        with open(self.data_dir / 'info.yml', 'r') as f:
            self.info_dict = yaml.safe_load(f)

        self.lidar_dir = self.data_dir / 'lidar'
        self.use_lidar = self.lidar_dir.exists()
        self.use_depth = False

        if self.use_lidar:
            print("✅ 检测到 LiDAR 目录，将使用 RGB + LiDAR(BEV) 双流输入")
        else:
            print("⚠️ 未找到 LiDAR 目录，将只返回 RGB；双流模型会报错，请检查数据")

        print(f"✅ 加载 {split} 数据集: {len(self.image_ids)} 帧")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        frame_id = int(image_id)

        # ---------- RGB ----------
        rgb_path = self.data_dir / 'rgb' / f'{image_id}.png'
        image = cv2.imread(str(rgb_path))
        if image is None:
            raise FileNotFoundError(f"无法读取图像: {rgb_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = image.shape[:2]

        # ---------- 相机内参 ----------
        if frame_id not in self.info_dict:
            raise KeyError(f"info.yml 中找不到帧 {frame_id}")

        info_data = self.info_dict[frame_id]
        info = info_data[0] if isinstance(info_data, list) else info_data
        K = np.array(info['cam_K'], dtype=np.float32).reshape(3, 3)

        # ---------- mask ----------
        mask_path = self.data_dir / 'mask' / f'{image_id}.png'
        if mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            mask = (mask > 0).astype(np.uint8)
        else:
            mask = np.ones((orig_h, orig_w), dtype=np.uint8)

        # ---------- bbox（先用原图 mask 算） ----------
        ys, xs = np.where(mask > 0)
        if len(xs) > 0:
            bbox = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)
        else:
            bbox = np.array([0, 0, orig_w - 1, orig_h - 1], dtype=np.float32)

        bbox = bbox / np.array([orig_w, orig_h, orig_w, orig_h], dtype=np.float32)

        # ---------- resize ----------
        target_size = self.config.image_size if self.config is not None else Config.image_size
        image = cv2.resize(image, (target_size, target_size))
        mask = cv2.resize(mask, (target_size, target_size), interpolation=cv2.INTER_NEAREST)

        # ---------- LiDAR / LaserScan ----------
        lidar_map = np.zeros((target_size, target_size), dtype=np.float32)

        if self.use_lidar:
            lidar_path = self.lidar_dir / f'{image_id}.npy'
            if lidar_path.exists():
                raw = np.load(str(lidar_path), allow_pickle=True)

                # 调用鲁棒版解析函数
                bev = laserscan_to_bev(
                    raw,
                    grid_size=256,
                    resolution=0.03,
                    range_max=8.0
                )

                lidar_map = cv2.resize(
                    bev,
                    (target_size, target_size),
                    interpolation=cv2.INTER_LINEAR
                )

                # 可选调试：只打印一次前几个样本
                if idx < 1:
                    print(f"[DEBUG] image_id={image_id}, raw_type={type(raw)}, raw_shape={getattr(raw, 'shape', None)}")

        # ---------- pose label ----------
        if frame_id not in self.gt_dict:
            raise KeyError(f"gt.yml 中找不到帧 {frame_id}")

        gt_data = self.gt_dict[frame_id]
        gt = gt_data[0] if isinstance(gt_data, list) else gt_data

        R = np.array(gt['cam_R_m2c'], dtype=np.float32).reshape(3, 3)
        t = np.array(gt['cam_t_m2c'], dtype=np.float32) / 1000.0  # mm -> m

        # ---------- augment ----------
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        # ---------- to tensor ----------
        image_t = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        image_t = (image_t - mean) / std

        lidar_t = torch.from_numpy(lidar_map.astype(np.float32)).unsqueeze(0)

        return {
            'image': image_t,                 # [3, H, W]
            'lidar': lidar_t,                 # [1, H, W]
            'bbox': torch.from_numpy(bbox).float(),
            'rotation': torch.from_numpy(R).float(),
            'translation': torch.from_numpy(t).float(),
            'camera_matrix': torch.from_numpy(K).float(),
            'mask': torch.from_numpy(mask.astype(np.float32)),
            'image_id': image_id
        }


def collate_fn(batch):
    return {
        'image': torch.stack([b['image'] for b in batch]),
        'lidar': torch.stack([b['lidar'] for b in batch]),
        'bbox': torch.stack([b['bbox'] for b in batch]),
        'rotation': torch.stack([b['rotation'] for b in batch]),
        'translation': torch.stack([b['translation'] for b in batch]),
        'camera_matrix': torch.stack([b['camera_matrix'] for b in batch]),
        'mask': torch.stack([b['mask'] for b in batch]),
        'image_ids': [b['image_id'] for b in batch]
    }

