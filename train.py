# train.py

import argparse
import random
from torch.utils.data import DataLoader
from model.model import UNet1D
from model.trainer import Trainer
from model.data_loader import ECGFullDataset
import torch
import sys
import json
import os
import numpy as np


MODEL_PRESETS = {
    "900k": {"features": [32, 64, 128], "num_heads": 4, "dropout": 0.2},
    "15m": {"features": [64, 128, 256, 512], "num_heads": 8, "dropout": 0.5},
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model_from_args(args) -> UNet1D:
    preset = MODEL_PRESETS[args.model_size]
    dropout = preset["dropout"] if args.dropout is None else args.dropout
    return UNet1D(
        num_classes=4,
        input_channels=1,
        features=preset["features"],
        dropout=dropout,
        num_heads=preset["num_heads"],
        residual_mhsa=args.residual_mhsa,
    )


def load_from_checkpoint(args, train_loader, val_loader, device):
    """Load model from checkpoint."""
    print("Loading model from checkpoint...")
    param_path = os.path.join(args.load_dir, "params.json")
    model_path = os.path.join(args.load_dir, "model.pth")
    optimizer_path = os.path.join(args.load_dir, "optimizer.pth")
    scheduler_path = os.path.join(args.load_dir, "lr_scheduler.pth")
    config_path = os.path.join(args.load_dir, "config.json")
    if not os.path.exists(config_path):
        config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(args.load_dir))), "config.json")

    if not all(os.path.exists(p) for p in [param_path, model_path, optimizer_path]):
        raise FileNotFoundError(
            f"Missing required checkpoint files (model.pth, optimizer.pth, params.json) in: {args.load_dir}"
        )

    with open(param_path, "r") as f:
        params = json.load(f)

    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            model = UNet1D(**json.load(f))
    else:
        model = build_model_from_args(args)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.num_epochs * len(train_loader),
        eta_min=args.base_lr,
    )

    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    optimizer.load_state_dict(torch.load(optimizer_path, map_location=device, weights_only=True))

    if os.path.exists(scheduler_path):
        try:
            scheduler.load_state_dict(torch.load(scheduler_path, map_location=device, weights_only=True))
            print("LR scheduler state loaded.")
        except Exception as e:
            print(f"Warning: Could not load LR scheduler state from {scheduler_path}: {e}")

    init_epoch = params.get("epoch", 1) + 1
    total_step = params.get("total_step", 0)
    best_val_f1 = params.get("best_val_f1", 0.0)

    trainer = Trainer(
        model, train_loader, args, val_loader, optimizer, device,
        lr_scheduler=scheduler, init_epoch=init_epoch, log_filepath=args.metrics_file,
    )
    trainer.total_step = total_step
    trainer.best_val_f1 = best_val_f1

    print(f"Resuming training from Epoch {init_epoch}, Total Steps: {total_step}")
    return trainer, model


def main():
    parser = argparse.ArgumentParser(description="Train ECG/MCG Segmentation Model")

    # Model Args
    parser.add_argument("--model_size", choices=["900k", "15m"], default="900k", help="UNet1D capacity preset")
    parser.add_argument("--dropout", type=float, default=None, help="Override preset dropout")
    parser.add_argument("--residual_mhsa", action="store_true", help="Use Pre-LN + sinusoidal PE + residual MHSA")

    # Training Process Args
    parser.add_argument("--num_epochs", type=int, default=60, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training")
    parser.add_argument("--val_batch_size", type=int, default=32, help="Batch size for validation")
    parser.add_argument("--clip", type=float, default=2.0, help="Gradient clipping value (0 to disable)")
    parser.add_argument("--dice_weight", type=float, default=0.25, help="Weight of macro soft Dice loss (0 disables)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--verbose_val", action="store_true", help="Print full validation report every epoch")

    # Checkpointing Args
    parser.add_argument("--from_check_point", action='store_true', default=False, help="Resume training from a checkpoint")
    parser.add_argument("--load_dir", type=str, default="MCG_segmentation/checkpoints", help="Directory containing checkpoint files")
    parser.add_argument("--save_dir", type=str, default="MCG_segmentation/trained_models/UNet_1D_900k_v2/checkpoints", help="Directory where model checkpoints will be saved")

    # Data & Augmentation Args
    parser.add_argument("--data_dir_train", type=str, default="MCG_segmentation/Datasets/train", help="Path to training data directory")
    parser.add_argument("--data_dir_val", type=str, default="MCG_segmentation/Datasets/val", help="Path to validation data directory")
    parser.add_argument("--sequence_length", type=int, default=500, help="Length of ECG sequence segments")
    parser.add_argument("--overlap", type=int, default=400, help="Overlap between consecutive sequence segments")
    parser.add_argument("--num_workers", type=int, default=0, help="Number of dataloader workers (0 recommended on macOS MPS)")
    parser.add_argument("--sinusoidal_noise_mag", type=float, default=0.04, help="Magnitude of sinusoidal noise added during training")
    parser.add_argument("--gaussian_noise_std", type=float, default=0.04, help="Standard deviation of Gaussian noise")
    parser.add_argument("--baseline_wander_mag", type=float, default=0.1, help="Magnitude of baseline wander")
    parser.add_argument("--augmentation_prob", type=float, default=0.80, help="Probability of applying each augmentation")
    parser.add_argument("--polarity_flip_prob", type=float, default=0.5, help="Probability of flipping signal polarity (x -> -x)")
    parser.add_argument("--time_stretch_min", type=float, default=0.75, help="Minimum time-stretch factor")
    parser.add_argument("--time_stretch_max", type=float, default=1.35, help="Maximum time-stretch factor")
    parser.add_argument("--time_shift_ratio", type=float, default=0.0, help="Max circular time-shift ratio (0 disables)")
    parser.add_argument("--mask_qtdb_tonset", action="store_true", help="Mask QTDB artificial T-onsets from loss and val metrics")

    # LR Scheduler Args
    parser.add_argument("--max_lr", type=float, default=1e-3, help="Maximum learning rate")
    parser.add_argument("--base_lr", type=float, default=1e-5, help="Minimum learning rate for CosineAnnealingLR")

    # Logging Arg
    parser.add_argument("--metrics_file", type=str, default="MCG_segmentation/trained_models/UNet_1D_900k_v2/training_metrics.csv", help="Path to CSV file for saving epoch metrics")

    args = parser.parse_args()
    seed_everything(args.seed)

    if args.from_check_point and not args.load_dir:
        parser.error("--load_dir is required when --from_check_point is set.")

    os.makedirs(args.save_dir, exist_ok=True)

    try:
        print("Setting up datasets...")
        train_dataset = ECGFullDataset(
            data_dir=args.data_dir_train,
            overlap=args.overlap,
            sequence_length=args.sequence_length,
            sinusoidal_noise_mag=args.sinusoidal_noise_mag,
            augmentation_prob=args.augmentation_prob,
            baseline_wander_mag=args.baseline_wander_mag,
            gaussian_noise_std=args.gaussian_noise_std,
            polarity_flip_prob=args.polarity_flip_prob,
            time_stretch_range=(args.time_stretch_min, args.time_stretch_max),
            time_shift_ratio=args.time_shift_ratio,
            mask_qtdb_tonset=args.mask_qtdb_tonset,
            return_loss_mask=args.mask_qtdb_tonset or (args.time_stretch_min < 1.0),
        )

        val_dataset = ECGFullDataset(
            data_dir=args.data_dir_val,
            sequence_length=1250,
            overlap=0,
            sinusoidal_noise_mag=0.0,
            augmentation_prob=0.0,
            baseline_wander_mag=0.0,
            gaussian_noise_std=0.0,
            mask_qtdb_tonset=args.mask_qtdb_tonset,
            return_loss_mask=args.mask_qtdb_tonset or (args.time_stretch_min < 1.0),
        )

        if len(train_dataset) == 0:
            print(f"Warning: Training dataset is empty. Check path: {args.data_dir_train}")
        if len(val_dataset) == 0:
            print(f"Warning: Validation dataset is empty. Check path: {args.data_dir_val}")
    except (FileNotFoundError, ValueError) as e:
        print(f"Error initializing datasets: {e}")
        sys.exit(1)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    print("Setting up dataloaders...")
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=pin,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.val_batch_size, drop_last=False,
        num_workers=args.num_workers, pin_memory=pin,
    )
    print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
    print(f"Training batches: {len(train_loader)}, Validation batches: {len(val_loader)}")

    if args.from_check_point:
        trainer, model = load_from_checkpoint(args, train_loader, val_loader, device)
    else:
        print("Initializing new model, optimizer, and scheduler...")
        model = build_model_from_args(args)
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.num_epochs * len(train_loader),
            eta_min=args.base_lr,
        )
        trainer = Trainer(
            model, train_loader, args, val_loader, optimizer, device,
            log_filepath=args.metrics_file, lr_scheduler=scheduler,
        )

    print("_________________________________________________________________")
    print("CONFIGURATION:")
    for arg, value in vars(args).items():
        print(f"{arg:>22}: {value}")
    print(f"{'Device':>22}: {device}")
    print(f"{'Trainable Params':>22}: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print("_________________________________________________________________", flush=True)

    try:
        trainer.train()
        print("Training finished successfully.")
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving final model state...")
        try:
            trainer.save_model(is_best=False)
            print("Model saved after interruption.")
        except Exception as save_e:
            print(f"Could not save model after interruption: {save_e}")
        sys.exit(0)
    except Exception as e:
        print(f"\nAn error occurred during training: {e}")
        import traceback
        traceback.print_exc()
        try:
            trainer.save_model(is_best=False)
        except Exception as save_e:
            print(f"Could not save model after error: {save_e}")
        sys.exit(1)
    finally:
        print("Training script finished.")


if __name__ == "__main__":
    main()
