# 数据预处理
import os
import shutil
from PIL import Image
import random
import numpy as np
from torchvision import transforms, datasets
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm
from .utils import mkdir_if_missing

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass

# 列出图像文件及其类别
def list_image_files(root, exts=('.jpg','.jpeg','.png','.bmp')):
    samples = []
    classes = []
    class_to_idx = {}
    for class_name in sorted(os.listdir(root)):
        cls_dir = os.path.join(root, class_name)
        if not os.path.isdir(cls_dir):
            continue
        if class_name not in class_to_idx:
            class_to_idx[class_name] = len(classes)
            classes.append(class_name)
        for fn in os.listdir(cls_dir):
            if fn.lower().endswith(exts):
                path = os.path.join(cls_dir, fn)
                samples.append((path, class_to_idx[class_name]))
    return samples, classes, class_to_idx

# 创建增强变换
def make_augment_transform(input_size=224, hflip=True, rotation=15, color_jitter=False):
    tlist = []
    tlist.append(transforms.Resize((input_size, input_size)))
    if hflip:
        tlist.append(transforms.RandomHorizontalFlip(p=0.5))
    if rotation and rotation > 0:
        tlist.append(transforms.RandomRotation(rotation))
    if color_jitter:
        tlist.append(transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2))
    return transforms.Compose(tlist)

# 划分数据集并保存
def split_and_save_dataset(cfg, out_root=None, augment_times=None):
    """
    将数据按 cfg 中 train/val/test 比例做分层划分并保存到 out_root（默认为 cfg.data.preprocessed_out）。
    在 train 文件夹上额外生成 augment_times 个增强图片并保存到 train 子目录。
    返回统计信息 dict。
    """
    if out_root is None:
        out_root = cfg['data'].get('preprocessed_out', 'pre_data')
    augment_times = cfg['data'].get('augment_times', 2) if augment_times is None else augment_times

    root = cfg['data']['root']
    input_size = int(cfg['data'].get('input_size', 224))
    aug_cfg = cfg['data'].get('augmentation', {})
    seed = int(cfg.get('seed', 42))

    set_seed(seed)

    print(f"[Preprocess] scanning dataset: {root}")
    samples, classes, class_to_idx = list_image_files(root)
    if len(samples) == 0:
        raise RuntimeError(f"No images found in {root}")
    print(f"[Preprocess] found {len(classes)} classes, {len(samples)} images")

    paths = [s[0] for s in samples]
    targets = np.array([s[1] for s in samples])

    train_ratio = cfg['data'].get('train_ratio', 0.8)
    val_ratio = cfg['data'].get('val_ratio', 0.1)
    test_ratio = cfg['data'].get('test_ratio', 0.1)
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(1 - train_ratio), random_state=seed)
    train_idx, rest_idx = next(sss1.split(np.zeros(len(targets)), targets))
    rest_targets = targets[rest_idx]
    rel_val_ratio = val_ratio / (val_ratio + test_ratio)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=(1 - rel_val_ratio), random_state=seed)
    val_idx_rel, test_idx_rel = next(sss2.split(np.zeros(len(rest_targets)), rest_targets))
    val_idx = rest_idx[val_idx_rel]
    test_idx = rest_idx[test_idx_rel]

    train_out = os.path.join(out_root, 'train')
    val_out = os.path.join(out_root, 'val')
    test_out = os.path.join(out_root, 'test')
    for d in [train_out, val_out, test_out]:
        mkdir_if_missing(d)
        for cls in classes:
            mkdir_if_missing(os.path.join(d, cls))

    print("[Preprocess] copying validation images...")
    for idx in tqdm(val_idx, desc="val copy"):
        src = paths[idx]
        cls = classes[targets[idx]]
        dst_dir = os.path.join(val_out, cls)
        shutil.copy2(src, dst_dir)
    print("[Preprocess] copying test images...")
    for idx in tqdm(test_idx, desc="test copy"):
        src = paths[idx]
        cls = classes[targets[idx]]
        dst_dir = os.path.join(test_out, cls)
        shutil.copy2(src, dst_dir)

    print("[Preprocess] copying training images (originals)...")
    for idx in tqdm(train_idx, desc="train copy"):
        src = paths[idx]
        cls = classes[targets[idx]]
        dst_dir = os.path.join(train_out, cls)
        shutil.copy2(src, dst_dir)

    print(f"[Preprocess] augmenting training images: augment_times={augment_times}")
    hflip = aug_cfg.get('hflip', True)
    rotation = aug_cfg.get('rotation', 15)
    color_jitter = aug_cfg.get('color_jitter', False)

    train_idx_sorted = sorted(list(train_idx))
    for _, idx in enumerate(tqdm(train_idx_sorted, desc="augment train")):
        src_path = paths[idx]
        cls = classes[targets[idx]]
        dst_dir = os.path.join(train_out, cls)
        try:
            img = Image.open(src_path).convert('RGB')
        except Exception as e:
            print(f"[Warn] open failed {src_path}: {e}")
            continue

        for k in range(augment_times):
            this_seed = cfg.get('seed', 42)
            random.seed(this_seed)
            np.random.seed(this_seed)
            try:
                import torch
                torch.manual_seed(this_seed)
            except Exception:
                pass

            aug_img = img.copy()
            if hflip and random.random() < 0.5:
                aug_img = aug_img.transpose(Image.FLIP_LEFT_RIGHT)
            if rotation and rotation > 0:
                angle = random.uniform(-rotation, rotation)
                aug_img = aug_img.rotate(angle, resample=Image.BILINEAR, expand=False)
            if color_jitter:
                try:
                    from PIL import ImageEnhance
                    b = 1.0 + random.uniform(-0.2, 0.2)
                    aug_img = ImageEnhance.Brightness(aug_img).enhance(b)
                    c = 1.0 + random.uniform(-0.2, 0.2)
                    aug_img = ImageEnhance.Contrast(aug_img).enhance(c)
                    s = 1.0 + random.uniform(-0.2, 0.2)
                    aug_img = ImageEnhance.Color(aug_img).enhance(s)
                except Exception:
                    pass

            aug_img = aug_img.resize((input_size, input_size), Image.BILINEAR)
            base = os.path.splitext(os.path.basename(src_path))[0]
            out_name = f"{base}_aug{str(k+1)}.jpg"
            out_path = os.path.join(dst_dir, out_name)
            i = 1
            while os.path.exists(out_path):
                out_path = os.path.join(dst_dir, f"{base}_aug{str(k+1)}_{i}.jpg")
                i += 1
            try:
                aug_img.save(out_path, quality=95)
            except Exception:
                out_path = os.path.join(dst_dir, f"{base}_aug{str(k+1)}.png")
                aug_img.save(out_path)

    # 统计各子集文件数
    def count_files(rootdir):
        total = 0
        per_cls = {}
        for cls in classes:
            d = os.path.join(rootdir, cls)
            if os.path.isdir(d):
                n = len([f for f in os.listdir(d) if f.lower().endswith(('.jpg','.jpeg','.png','.bmp'))])
            else:
                n = 0
            per_cls[cls] = n
            total += n
        return per_cls, total

    train_counts, train_total = count_files(train_out)
    val_counts, val_total = count_files(val_out)
    test_counts, test_total = count_files(test_out)

    print(f"[Preprocess Done] train: {train_total}, val: {val_total}, test: {test_total}, output: {out_root}")
    return {
        'train_total': train_total,
        'val_total': val_total,
        'test_total': test_total,
        'train_counts': train_counts,
        'val_counts': val_counts,
        'test_counts': test_counts,
        'out_root': out_root,
        'classes': classes
    }

# 创建dataloaders
from torchvision import transforms as T
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
def create_dataloaders(cfg):
    root = cfg['data']['preprocessed_out']
    input_size = int(cfg['data'].get('input_size', 224))
    mean = tuple(cfg['data'].get('mean', [0.485,0.456,0.406]))
    std = tuple(cfg['data'].get('std', [0.229,0.224,0.225]))
    aug = cfg['data'].get('augmentation', {})

    train_transform = T.Compose([
        T.Resize((input_size, input_size)),
        T.RandomHorizontalFlip() if aug.get('hflip', True) else T.Lambda(lambda x: x),
        T.RandomRotation(aug.get('rotation', 15)) if aug.get('rotation', 0) > 0 else T.Lambda(lambda x: x),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std)
    ])
    val_transform = T.Compose([
        T.Resize((input_size, input_size)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std)
    ])

    # 如果root下存在 train/val/test 子目录，则直接以这些目录为数据源
    train_dir = os.path.join(root, 'train')
    val_dir = os.path.join(root, 'val')
    test_dir = os.path.join(root, 'test')
    if os.path.isdir(train_dir) and os.path.isdir(val_dir) and os.path.isdir(test_dir):
        print("[Data] detected preprocessed structure. Loading from train/val/test subfolders.")
        train_ds = ImageFolder(root=train_dir, transform=train_transform)
        val_ds = ImageFolder(root=val_dir, transform=val_transform)
        test_ds = ImageFolder(root=test_dir, transform=val_transform)
        classes = train_ds.classes

    batch_size = cfg['data'].get('batch_size', 32)
    num_workers = cfg['data'].get('num_workers', 4)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, classes, input_size