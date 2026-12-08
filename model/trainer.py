import torch
import torch.nn.functional as F
import time
import json
import os
import csv
import warnings

import numpy as np
try:
    from tqdm import tqdm
except ImportError:
    class _DummyBar:
        def __init__(self, iterable, *args, **kwargs):
            self._it = iterable
        def __iter__(self):
            return iter(self._it)
        def set_postfix(self, *args, **kwargs):
            pass
    tqdm = _DummyBar


def _classification_metrics(y_true, y_pred, num_classes: int = 4):
    """Fast pure-NumPy confusion matrix, accuracy, per-class P/R/F1, and macro F1."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    cm = np.bincount(yt * num_classes + yp, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    total = cm.sum()
    acc = float(np.trace(cm) / total) if total > 0 else 0.0
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2.0 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    present = cm.sum(axis=1) > 0
    macro_f1 = float(f1[present].mean()) if np.any(present) else 0.0
    return acc, macro_f1, cm, prec, rec, f1


def masked_focal_dice_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    alpha: float = 0.25,
    gamma: float = 2.0,
    dice_weight: float = 0.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute per-timestep masked Focal Loss plus optional macro Soft Dice Loss.

    Args:
        logits: (B, T, C) raw class logits.
        labels: (B, T) integer class targets in [0, C).
        valid_mask: optional (B, T) float mask in {0, 1}; masked tokens contribute zero.
        alpha: focal loss scaling factor.
        gamma: focal loss focusing exponent.
        dice_weight: weight for macro soft Dice loss (0 disables Dice).
        eps: numerical smoothing constant for Dice denominator.
    """
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    true_log_p = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    true_p = probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    focal = -alpha * ((1.0 - true_p) ** gamma) * true_log_p

    if valid_mask is not None:
        mask = valid_mask.to(logits.dtype)
        denom_tok = mask.sum().clamp_min(1.0)
        focal_loss = (focal * mask).sum() / denom_tok
    else:
        mask = None
        focal_loss = focal.mean()

    if dice_weight <= 0.0:
        return focal_loss

    num_classes = logits.size(-1)
    targets_oh = F.one_hot(labels, num_classes=num_classes).to(probs.dtype)
    if mask is not None:
        m = mask.unsqueeze(-1)
        probs_m = probs * m
        targets_m = targets_oh * m
    else:
        probs_m = probs
        targets_m = targets_oh

    reduce_dims = tuple(range(probs_m.ndim - 1))
    intersection = (probs_m * targets_m).sum(dim=reduce_dims)
    denom = probs_m.sum(dim=reduce_dims) + targets_m.sum(dim=reduce_dims)
    dice_per_class = (2.0 * intersection + eps) / (denom + eps)
    dice_loss = 1.0 - dice_per_class.mean()
    return focal_loss + dice_weight * dice_loss


class Trainer(object):
    def __init__(self, model, train_loader, args, val_loader, optimizer, device,
                log_filepath: str,
                lr_scheduler=None,
                init_epoch=1):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.args = args
        self.step = 0
        self.total_step = 0
        self.epoch = init_epoch
        self.last_epoch = args.num_epochs
        self.best_val_f1 = 0
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.device = device
        self.log_filepath = log_filepath
        self.losses = []
        self.dice_weight = float(getattr(args, "dice_weight", 0.0))
        self.verbose_val = bool(getattr(args, "verbose_val", False))

        # Constants for metrics
        self.CLASS_NAMES = {0: "No Wave", 1: "P Wave", 2: "QRS", 3: "T Wave"}
        
        self._init_log_file()

        print("\n" + "="*50)
        print("Trainer Initialization")
        print("="*50)
        print(f"Model: {type(self.model).__name__}")
        print(f"Log File: {self.log_filepath}")
        print(f"Device: {self.device}")
        print(f"Dice Weight: {self.dice_weight}")
        print("="*50 + "\n")

    def _init_log_file(self):
        log_dir = os.path.dirname(self.log_filepath)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir)
        if not os.path.exists(self.log_filepath):
            with open(self.log_filepath, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_f1_macro", "learning_rate"])

    def _log_epoch_metrics(self, epoch_metrics: dict):
        header = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_f1_macro", "learning_rate"]
        row = [epoch_metrics.get(key, 'N/A') for key in header]
        with open(self.log_filepath, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)

    def _extract_significant_points(self, labels):
        points = {1: {'onsets': [], 'offsets': []}, 2: {'onsets': [], 'offsets': []}, 3: {'onsets': [], 'offsets': []}}
        if not labels: return points
        
        # Add a sentinel value to ensure the last segment is processed
        labels_with_sentinel = np.append(np.array(labels), -1)
        
        current_label = labels_with_sentinel[0]
        start_idx = 0
        
        for i in range(1, len(labels_with_sentinel)):
            if labels_with_sentinel[i] != current_label:
                if current_label in points:
                    points[current_label]['onsets'].append(start_idx)
                    points[current_label]['offsets'].append(i - 1)
                current_label = labels_with_sentinel[i]
                start_idx = i
        return points

    def _evaluate_detection_metrics(self, all_preds, all_labels, sequence_length, sample_rate=250, tolerance_ms=150):
        tolerance_samples = int((tolerance_ms / 1000) * sample_rate)
        stats = {wave: {f'{pt}_{metric}': 0 for pt in ['TP', 'FP', 'FN'] for metric in ['onset', 'offset']} |
                {f'{pt}_errors': [] for pt in ['onset', 'offset']} for wave in [1, 2, 3]}
        
        num_sequences = len(all_labels) // sequence_length
        for i in range(num_sequences):
            start = i * sequence_length
            end = start + sequence_length
            true_seq = all_labels[start:end]
            pred_seq = all_preds[start:end]
            
            true_pts = self._extract_significant_points(true_seq)
            pred_pts = self._extract_significant_points(pred_seq)
            
            for wave in [1, 2, 3]:
                for pt_type in ['onsets', 'offsets']:
                    gt_points = true_pts[wave][pt_type]
                    pred_points = pred_pts[wave][pt_type]
                    matched_gt = [False] * len(gt_points)
                    
                    for p_point in pred_points:
                        found_match = False
                        for j, t_point in enumerate(gt_points):
                            if not matched_gt[j] and abs(p_point - t_point) <= tolerance_samples:
                                stats[wave][f'TP_{pt_type[:-1]}'] += 1
                                stats[wave][f'{pt_type[:-1]}_errors'].append(p_point - t_point)
                                matched_gt[j] = True
                                found_match = True
                                break # Match found, move to next predicted point
                        if not found_match:
                            stats[wave][f'FP_{pt_type[:-1]}'] += 1
                    
                    stats[wave][f'FN_{pt_type[:-1]}'] += matched_gt.count(False)

        print(f"\n=== Validation Significant Point Detection Metrics (Tolerance: ±{tolerance_ms} ms) ===")
        for wave in [1, 2, 3]:
            name = self.CLASS_NAMES[wave]
            for point in ['onset', 'offset']:
                TP = stats[wave][f'TP_{point}']
                FP = stats[wave][f'FP_{point}']
                FN = stats[wave][f'FN_{point}']
                errors = np.array(stats[wave][f'{point}_errors'])
                
                mean_err = errors.mean() if len(errors) > 0 else 0
                std_err = errors.std() if len(errors) > 0 else 0
                Se = TP / (TP + FN) if (TP + FN) > 0 else 0
                PPV = TP / (TP + FP) if (TP + FP) > 0 else 0
                F1 = 2 * PPV * Se / (PPV + Se) if (PPV + Se) > 0 else 0
                
                print(f"\n{name} {point.capitalize()}:")
                print(f"  TP={TP}, FP={FP}, FN={FN}")
                print(f"  Mean Error: {mean_err:.2f} samples ({mean_err / sample_rate * 1000:.2f} ms)")
                print(f"  Std Dev:    {std_err:.2f} samples ({std_err / sample_rate * 1000:.2f} ms)")
                print(f"  Sensitivity (Se): {Se:.4f}, Precision (PPV): {PPV:.4f}, F1 Score: {F1:.4f}")
        print("="*65)

    def _unpack_batch(self, batch):
        if len(batch) == 3:
            signals, labels, valid_mask = batch
            signals = signals.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True).long()
            valid_mask = valid_mask.to(self.device, non_blocking=True)
            return signals, labels, valid_mask
        signals, labels = batch
        signals = signals.to(self.device, non_blocking=True)
        labels = labels.to(self.device, non_blocking=True).long()
        return signals, labels, None

    def train(self):
        print("\n" + "="*50)
        print("Starting Training")
        print("="*50)
        self.model.to(self.device)

        while self.epoch <= self.last_epoch:
            epoch_start_time = time.time()
            self.model.train()
            epoch_losses, epoch_acc, epoch_steps = 0.0, 0.0, 0

            train_bar = tqdm(
                self.train_loader,
                desc=f"Epoch {self.epoch}/{self.last_epoch} Training",
                leave=False,
                disable=not os.isatty(1),
            )
            for batch in train_bar:
                self.optimizer.zero_grad(set_to_none=True)
                signals, labels, valid_mask = self._unpack_batch(batch)

                logits = self.model(signals)
                loss = masked_focal_dice_loss(
                    logits, labels, valid_mask=valid_mask, dice_weight=self.dice_weight
                )
                loss.backward()
                if hasattr(self.args, 'clip') and self.args.clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.clip)
                self.optimizer.step()

                if self.lr_scheduler and not isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.lr_scheduler.step()

                with torch.no_grad():
                    preds = torch.argmax(logits, dim=-1)
                    correct = (preds == labels).float()
                    if valid_mask is not None:
                        acc_step = (correct * valid_mask).sum().item() / max(valid_mask.sum().item(), 1.0)
                    else:
                        acc_step = correct.mean().item()
                    epoch_acc += acc_step

                epoch_losses += loss.item()
                epoch_steps += 1
                self.total_step += 1
                train_bar.set_postfix({'Loss': f'{epoch_losses / epoch_steps:.4f}', 'Acc': f'{epoch_acc / epoch_steps:.4f}'})

            avg_epoch_loss = epoch_losses / max(len(self.train_loader), 1)
            avg_epoch_acc = epoch_acc / max(len(self.train_loader), 1)
            train_time = time.time() - epoch_start_time

            val_loss, val_acc, val_f1 = self.validate()

            if self.lr_scheduler and isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.lr_scheduler.step(val_loss)

            lr_now = self.optimizer.param_groups[0]['lr']
            self._log_epoch_metrics({
                "epoch": self.epoch, "train_loss": avg_epoch_loss, "train_acc": avg_epoch_acc,
                "val_loss": val_loss, "val_acc": val_acc, "val_f1_macro": val_f1,
                "learning_rate": lr_now,
            })

            marker = ""
            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                self.save_model(is_best=True)
                marker = " *best*"
            print(
                f"Epoch {self.epoch:3d}/{self.last_epoch} | "
                f"tr_loss={avg_epoch_loss:.4f} tr_acc={avg_epoch_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f} | "
                f"lr={lr_now:.2e} ({train_time:.1f}s){marker}",
                flush=True,
            )
            if self.epoch % 10 == 0:
                self.save_model(is_best=False)

            self.epoch += 1
        print("Training Finished", flush=True)

    def validate(self):
        val_start_time = time.time()
        self.model.eval()
        all_preds, all_labels = [], []
        masked_preds, masked_labels = [], []
        total_val_loss = 0.0

        val_bar = tqdm(
            self.val_loader,
            desc=f"Epoch {self.epoch}/{self.last_epoch} Validation",
            leave=False,
            disable=not os.isatty(1),
        )

        with torch.no_grad():
            for batch in val_bar:
                signals, labels, valid_mask = self._unpack_batch(batch)

                logits = self.model(signals)
                loss = masked_focal_dice_loss(
                    logits, labels, valid_mask=valid_mask, dice_weight=self.dice_weight
                )
                total_val_loss += loss.item()

                predicted_indices_pt = torch.argmax(logits, dim=-1)
                pred_np = predicted_indices_pt.cpu().numpy()
                lbl_np = labels.cpu().numpy()
                all_preds.extend(pred_np.reshape(-1).tolist())
                all_labels.extend(lbl_np.reshape(-1).tolist())

                if valid_mask is not None:
                    keep = valid_mask.cpu().numpy() > 0.5
                    masked_preds.extend(pred_np[keep].tolist())
                    masked_labels.extend(lbl_np[keep].tolist())
                else:
                    masked_preds.extend(pred_np.reshape(-1).tolist())
                    masked_labels.extend(lbl_np.reshape(-1).tolist())

        avg_val_loss = total_val_loss / max(len(self.val_loader), 1)
        acc, f1, cm, prec, rec, f1_cls = _classification_metrics(
            masked_labels, masked_preds, num_classes=len(self.CLASS_NAMES)
        )

        if self.verbose_val or self.epoch == self.last_epoch:
            print(f"\nValidation Loss: {avg_val_loss:.4f}, Acc: {acc:.4f}, Macro F1: {f1:.4f}")
            for i in range(len(self.CLASS_NAMES)):
                name = self.CLASS_NAMES.get(i, f"Class {i}")
                print(
                    f"  {name:>8}: prec={prec[i]:.4f} rec={rec[i]:.4f} f1={f1_cls[i]:.4f} "
                    f"support={int(cm[i].sum())}"
                )
            sequence_length = getattr(self.val_loader.dataset, 'sequence_length', 500)
            self._evaluate_detection_metrics(all_preds, all_labels, sequence_length=sequence_length)
            print(f"Validation finished in {time.time() - val_start_time:.2f}s")

        self.model.train()
        return avg_val_loss, acc, f1

    def save_model(self, is_best=False):
        save_dir = os.path.join(self.args.save_dir, "best" if is_best else f"checkpoint_epoch_{self.epoch}")
        os.makedirs(save_dir, exist_ok=True)

        torch.save(self.model.state_dict(), os.path.join(save_dir, "model.pth"))
        torch.save(self.optimizer.state_dict(), os.path.join(save_dir, "optimizer.pth"))
        if self.lr_scheduler:
            torch.save(self.lr_scheduler.state_dict(), os.path.join(save_dir, "lr_scheduler.pth"))

        if hasattr(self.model, "config"):
            with open(os.path.join(save_dir, "config.json"), "w") as f:
                json.dump(self.model.config, f, indent=4)
            parent_dir = os.path.dirname(os.path.abspath(self.args.save_dir))
            if os.path.isdir(parent_dir):
                with open(os.path.join(parent_dir, "config.json"), "w") as f:
                    json.dump(self.model.config, f, indent=4)

        params = {
            "epoch": self.epoch,
            "total_step": self.total_step,
            "best_val_f1": self.best_val_f1,
            "args": vars(self.args),
        }
        with open(os.path.join(save_dir, "params.json"), "w") as f:
            json.dump(params, f, indent=4)

    def focal_loss(self, logits, labels, alpha=0.25, gamma=2.0):
        return masked_focal_dice_loss(logits, labels, valid_mask=None, alpha=alpha, gamma=gamma, dice_weight=0.0)