# run.py
import argparse
import os
from src.utils import set_seed, load_yaml, mkdir_if_missing, save_config
from src.preprocess import create_dataloaders, split_and_save_dataset
from src.train import train_loop
from src.eval import evaluate
from src.cam import make_cam_images

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config.yaml')
    parser.add_argument('--mode', type=str, default='train', choices=['preprocess','train','eval','cam','info'], help='run mode')
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    mkdir_if_missing(cfg['paths']['logs_dir'])
    mkdir_if_missing(cfg['paths']['ckpt_dir'])
    mkdir_if_missing(cfg['paths']['outputs_dir'])
    save_config(args.config, cfg['paths']['logs_dir'])
    set_seed(cfg.get('seed', 42))

    if args.mode == 'preprocess':
        out_root = cfg['data'].get('preprocessed_out', 'pre_data')
        augment_times = cfg['data'].get('augment_times', 2)
        stats = split_and_save_dataset(cfg, out_root=out_root, augment_times=augment_times)
        print(f"[Preprocess] Done. stats: {stats}")
        return

    train_loader, val_loader, test_loader, classes, input_size = create_dataloaders(cfg)
    cfg['model']['num_classes'] = len(classes)

    if args.mode == 'train':
        best_path = train_loop(cfg, train_loader, val_loader, classes, input_size)
        print(f"[Done] training finished. best checkpoint: {best_path}")
    elif args.mode == 'eval':
        metrics = evaluate(cfg, test_loader, classes, input_size)
        print("[Done] evaluation finished.")
    elif args.mode == 'cam':
        make_cam_images(cfg, classes, input_size, num_images=cfg['cam'].get('num_images',20))
    elif args.mode == 'info':
        # optional: if you have src/info.py implement accordingly
        from src.info import main as info_main
        info_main(args.config)

if __name__ == '__main__':
    main()
