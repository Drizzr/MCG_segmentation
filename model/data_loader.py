# model/data_loader.py

import os
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import logging
from typing import List, Tuple
import matplotlib.pyplot as plt
import math
from matplotlib.lines import Line2D


def _label_runs_1d(labels: np.ndarray, cls: int) -> List[Tuple[int, int]]:
    """Return inclusive (start, end) sample indices for contiguous runs of `cls`."""
    mask = np.concatenate(([False], labels == cls, [False]))
    edges = np.flatnonzero(mask[1:] != mask[:-1])
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def compute_qtdb_tonset_mask(labels: torch.Tensor, sample_rate: float = 250.0) -> torch.Tensor:
    """Build a float32 validity mask (1=valid, 0=ignore) masking QTDB's artificial T-onsets.

    QTDB lacks cardiologist T-onset annotations; `create_dataset.py` inserts a random
    N(100 ms, 20 ms) gap after QRS offset and relabels the start of the T interval as 0.
    This masks the uncertain ST-gap + rising T foot `[qrs_off + 3, min(t_off - 4, midpoint)]`
    while keeping QRS offset, P waves, the T peak/tail, and the real T offset unmasked.
    """
    lbl_np = labels.detach().cpu().numpy()
    n = lbl_np.shape[0]
    mask = np.ones(n, dtype=np.float32)
    qrs_runs = _label_runs_1d(lbl_np, 2)
    t_runs = _label_runs_1d(lbl_np, 3)
    max_st_gap = int(round(0.30 * sample_rate))
    fallback_pre = int(round(0.12 * sample_rate))

    for t_on, t_off in t_runs:
        prev_q_off = None
        for _, q_off in qrs_runs:
            if q_off < t_on:
                prev_q_off = q_off
            else:
                break
        if prev_q_off is not None and (t_on - prev_q_off) <= max_st_gap:
            m_start = prev_q_off + 3
        else:
            m_start = max(0, t_on - fallback_pre)
        m_end = min(t_off - 4, (t_on + t_off) // 2)
        if m_start <= m_end:
            seg_lbl = lbl_np[m_start : m_end + 1]
            # Never mask real P (1) or QRS (2) labels
            ignorable = (seg_lbl == 0) | (seg_lbl == 3)
            mask[m_start : m_end + 1][ignorable] = 0.0

    return torch.from_numpy(mask)


class ECGFullDataset(Dataset):
    """
    Dataset that loads ECG data, applies augmentations, normalizes, and returns
    1D sequences with labels (and optional per-timestep validity masks) for 1D models.
    """
    def __init__(
        self,
        data_dir: str,
        label_column: str = "train_label",
        file_extension: str = ".csv",
        sequence_length: int = 512,
        overlap: int = 256,
        # --- Original Augmentation Parameters (for backward compatibility) ---
        sinusoidal_noise_mag: float = 0.05,
        gaussian_noise_std: float = 0.02,
        baseline_wander_mag: float = 0.05,
        baseline_wander_freq_max: float = 0.5,
        augmentation_prob: float = 0.5,
        # --- Additional Augmentation & Masking Parameters (disabled by default) ---
        amplitude_scale_range: Tuple[float, float] = (1.0, 1.0),
        time_shift_ratio: float = 0.0,
        polarity_flip_prob: float = 0.0,
        time_stretch_range: Tuple[float, float] = (1.0, 1.0),
        sample_rate: float = 250.0,
        mask_qtdb_tonset: bool = False,
        return_loss_mask: bool = False,
    ):
        self.data_dir = data_dir
        self.label_column = label_column
        self.file_extension = file_extension
        self.sequence_length = sequence_length
        self.overlap = overlap

        # Augmentation parameters
        self.sinusoidal_noise_mag = sinusoidal_noise_mag
        self.gaussian_noise_std = gaussian_noise_std
        self.baseline_wander_mag = baseline_wander_mag
        self.baseline_wander_freq_max = baseline_wander_freq_max
        self.augmentation_prob = augmentation_prob
        self.amplitude_scale_range = amplitude_scale_range
        self.time_shift_ratio = time_shift_ratio
        self.polarity_flip_prob = polarity_flip_prob
        if time_stretch_range[0] <= 0 or time_stretch_range[0] > time_stretch_range[1]:
            raise ValueError(f"time_stretch_range must satisfy 0 < lo <= hi, got {time_stretch_range}")
        self.time_stretch_range = time_stretch_range
        self.sample_rate = float(sample_rate)
        self.mask_qtdb_tonset = mask_qtdb_tonset
        self.return_loss_mask = return_loss_mask

        self.recordings: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.windows: List[Tuple[int, int]] = []
        self.recording_names: List[str] = []
        # Zero-copy tensor views kept for backward compatibility with callers accessing .sequences / .sequence_labels
        self.sequences: List[torch.Tensor] = []
        self.sequence_labels: List[torch.Tensor] = []

        self._load_and_slice_all()

        if not self.windows:
            logging.warning(f"Dataset initialization resulted in zero sequences. Check data_dir ('{data_dir}') and file contents.")

    def _load_and_slice_all(self):
        if not os.path.exists(self.data_dir):
            logging.error(f"Data directory not found: {self.data_dir}")
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        files = sorted(f for f in os.listdir(self.data_dir) if f.endswith(self.file_extension) and not f.startswith('.'))
        if not files:
            logging.error(f"No '{self.file_extension}' files found in {self.data_dir}")
            raise ValueError(f"No '{self.file_extension}' files found in {self.data_dir}")
        num_processed = 0
        for fname in files:
            try:
                file_path = os.path.join(self.data_dir, fname)
                df = pd.read_csv(file_path)

                labels = torch.tensor(df[self.label_column].values, dtype=torch.long)
                signal_pd = pd.to_numeric(df["wave_form"], errors='coerce')
                signal = torch.tensor(signal_pd.values, dtype=torch.float32)
                if self.mask_qtdb_tonset and fname.startswith("sel"):
                    valid_mask = compute_qtdb_tonset_mask(labels, sample_rate=self.sample_rate)
                else:
                    valid_mask = torch.ones_like(signal, dtype=torch.float32)
                self._slice_channel_sequences(signal, labels, valid_mask, fname)
                num_processed += 1
            except pd.errors.EmptyDataError:
                logging.warning(f"Skipping {fname}: Empty file.")
            except Exception as e:
                logging.error(f"Error loading/processing {fname}: {e}", exc_info=True)

        logging.info(f"Loaded and sliced {len(self.windows)} sequences from {num_processed} files.")

    def _slice_channel_sequences(
        self,
        signal: torch.Tensor,
        labels: torch.Tensor,
        valid_mask: torch.Tensor,
        fname: str = "",
    ):
        stride = self.sequence_length - self.overlap
        if stride <= 0:
            logging.error(f"Stride must be positive. Current stride: {stride}")
            return
        total_length = signal.shape[0]
        if total_length < self.sequence_length:
            return
        rec_idx = len(self.recordings)
        self.recordings.append((signal, labels, valid_mask))
        self.recording_names.append(fname)
        for start in range(0, total_length - self.sequence_length + 1, stride):
            self.windows.append((rec_idx, start))
            self.sequences.append(signal[start : start + self.sequence_length])
            self.sequence_labels.append(labels[start : start + self.sequence_length])

    def __len__(self):
        return len(self.windows)

    def _extract_window(
        self,
        rec_sig: torch.Tensor,
        rec_lbl: torch.Tensor,
        rec_msk: torch.Tensor,
        start: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        L = self.sequence_length
        total_len = rec_sig.shape[0]
        lo, hi = self.time_stretch_range
        if (lo != 1.0 or hi != 1.0) and torch.rand(1).item() < self.augmentation_prob:
            factor = float(lo) if lo == hi else float(torch.empty(1).uniform_(lo, hi).item())
            # factor > 1 stretches wave durations (slower HR -> shorter source window stretched to L)
            # factor < 1 compresses wave durations (faster HR -> longer source window compressed to L)
            l_src = max(16, int(round(L / factor)))
            center = start + L // 2
            if l_src <= total_len:
                src_start = max(0, min(total_len - l_src, center - l_src // 2))
                sig_src = rec_sig[src_start : src_start + l_src]
                lbl_src = rec_lbl[src_start : src_start + l_src]
                msk_src = rec_msk[src_start : src_start + l_src]
                signal = F.interpolate(sig_src[None, None, :], size=L, mode="linear", align_corners=False)[0, 0]
                labels = F.interpolate(lbl_src[None, None, :].float(), size=L, mode="nearest-exact")[0, 0].long()
                valid_mask = F.interpolate(msk_src[None, None, :], size=L, mode="nearest-exact")[0, 0]
                return signal, labels, valid_mask
            else:
                l_out = max(16, min(L, int(round(total_len * factor))))
                sig_rs = F.interpolate(rec_sig[None, None, :], size=l_out, mode="linear", align_corners=False)[0, 0]
                lbl_rs = F.interpolate(rec_lbl[None, None, :].float(), size=l_out, mode="nearest-exact")[0, 0].long()
                msk_rs = F.interpolate(rec_msk[None, None, :], size=l_out, mode="nearest-exact")[0, 0]
                pad_total = L - l_out
                pad_left = pad_total // 2
                pad_right = pad_total - pad_left
                signal = F.pad(sig_rs[None, None, :], (pad_left, pad_right), mode="replicate")[0, 0]
                labels = F.pad(lbl_rs, (pad_left, pad_right), value=0)
                valid_mask = F.pad(msk_rs, (pad_left, pad_right), value=0.0)
                return signal, labels, valid_mask

        signal = rec_sig[start : start + L].clone()
        labels = rec_lbl[start : start + L].clone()
        valid_mask = rec_msk[start : start + L].clone()
        return signal, labels, valid_mask

    def __getitem__(self, idx):
        # --- 1. INITIALIZATION & OPTIONAL SOURCE-SLICED TIME STRETCH ---
        rec_idx, start = self.windows[idx]
        rec_sig, rec_lbl, rec_msk = self.recordings[rec_idx]
        signal, labels, valid_mask = self._extract_window(rec_sig, rec_lbl, rec_msk, start)

        # --- 2. AUGMENTATIONS ---
        # Polarity Flip (independent of augmentation_prob for balanced +/- training)
        if self.polarity_flip_prob > 0 and torch.rand(1).item() < self.polarity_flip_prob:
            signal = -signal

        # Amplitude Scaling
        if self.amplitude_scale_range[0] != self.amplitude_scale_range[1] and torch.rand(1).item() < self.augmentation_prob:
            scale = torch.rand(1).item() * (self.amplitude_scale_range[1] - self.amplitude_scale_range[0]) + self.amplitude_scale_range[0]
            signal = signal * scale

        # Time Shifting (roll signal, labels, and valid_mask together)
        if self.time_shift_ratio > 0 and torch.rand(1).item() < self.augmentation_prob:
            seq_len = signal.size(0)
            max_shift = int(self.time_shift_ratio * seq_len)
            if max_shift > 0:
                shift = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
                signal = torch.roll(signal, shifts=shift, dims=0)
                labels = torch.roll(labels, shifts=shift, dims=0)
                valid_mask = torch.roll(valid_mask, shifts=shift, dims=0)

        # Physical time vector in seconds (created lazily for time-based noise)
        time = None

        # Baseline Wander
        if self.baseline_wander_mag > 0 and torch.rand(1).item() < self.augmentation_prob:
            if time is None:
                time = torch.arange(signal.size(0), dtype=torch.float32, device=signal.device) / self.sample_rate
            bw_noise = torch.zeros_like(signal)
            num_bw_components = torch.randint(1, 3, (1,)).item()
            for _ in range(num_bw_components):
                freq = torch.rand(1).item() * self.baseline_wander_freq_max
                amplitude = (torch.rand(1).item() - 0.5) * 2 * self.baseline_wander_mag
                phase = torch.rand(1).item() * 2 * math.pi
                bw_noise += amplitude * torch.sin(2 * math.pi * freq * time + phase)
            signal = signal + bw_noise

        # Gaussian Noise
        if self.gaussian_noise_std > 0 and torch.rand(1).item() < self.augmentation_prob:
            noise = torch.randn_like(signal) * self.gaussian_noise_std
            signal = signal + noise

        # Sinusoidal Noise (1-29 Hz)
        if self.sinusoidal_noise_mag > 0 and torch.rand(1).item() < self.augmentation_prob:
            if time is None:
                time = torch.arange(signal.size(0), dtype=torch.float32, device=signal.device) / self.sample_rate
            sinusoidal_noise = torch.zeros_like(signal)
            num_components = torch.randint(2, 5, (1,)).item()
            for _ in range(num_components):
                freq = torch.randint(1, 30, (1,)).item()
                amplitude = torch.rand(1).item() * self.sinusoidal_noise_mag
                phase = torch.rand(1).item() * 2 * math.pi
                sinusoidal_noise += amplitude * torch.sin(2 * math.pi * freq * time + phase)
            signal = signal + sinusoidal_noise

        # --- 3. NORMALIZATION ---
        signal_mean = signal.mean()
        if not torch.isnan(signal_mean) and not torch.isinf(signal_mean):
            signal = signal - signal_mean

        max_val = signal.abs().max()
        if max_val > 1e-6:
            signal = signal / max_val

        # --- 4. FINAL FORMATTING ---
        final_signal_output = signal.unsqueeze(0)

        if self.return_loss_mask:
            return final_signal_output, labels, valid_mask
        return final_signal_output, labels


# --- Updated __main__ block to demonstrate new features ---
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    # Colors for plotting labels on signal
    TEST_CLASS_COLORS = {0: "silver", 1: "blue", 2: "red", 3: "green"}
    CLASS_NAMES = {0: "No Wave", 1: "P Wave", 2: "QRS-Complex", 3: "T Wave"}

    try:
        print("--- Testing ECGFullDataset for 1D Output with Enhanced Augmentations ---")
        test_dataset = ECGFullDataset(
            data_dir="MCG_segmentation/Datasets/val", # Adjust path if needed
            overlap=400,
            sequence_length=500,
            augmentation_prob=0.8, # Set to 1.0 to guarantee augmentations for visualization
            # Original augmentations
            sinusoidal_noise_mag=0.04,
            gaussian_noise_std=0.04,
            baseline_wander_mag=0.1,

        )

        if len(test_dataset) == 0:
            print("Dataset is empty. Check path and data.")
        else:
            test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)
            print(f"Dataset loaded with {len(test_dataset)} samples.")

            # Expecting 2 items: signal, labels
            signal_batch, labels_batch = next(iter(test_loader))

            print("\nShapes of first batch element:")
            print("Processed Signal Shape:", signal_batch.shape) # Should be (1, 1, T)
            print("Label Shape:", labels_batch.shape) # Should be (1, T)

            # Prepare for plotting
            signal_single = signal_batch.squeeze(0).squeeze(0).cpu().numpy()
            labels_single = labels_batch.squeeze(0).cpu().numpy()
            time_axis = np.arange(signal_single.shape[0])

            # Create plot
            fig, ax = plt.subplots(figsize=(12, 4), dpi=150)
            fig.suptitle(f"Example 1D Output from ECGFullDataset (Seq Length: {test_dataset.sequence_length})", fontsize=14)

            # Plot: Processed Signal with Labels
            ax.plot(time_axis, signal_single, color='black', linewidth=1.0, label='Processed Signal')
            for t in range(signal_single.shape[0]):
                color = TEST_CLASS_COLORS.get(labels_single[t], 'magenta')
                ax.scatter(t, signal_single[t], color=color, s=15, zorder=3)

            ax.set_ylabel("Amplitude (Normalized)")
            ax.set_title("Augmented & Normalized Signal with Ground Truth Labels")
            ax.grid(True, linestyle=':', alpha=0.7)

            legend_elements = [Line2D([0], [0], color='black', lw=1, label='Signal')]
            for lbl, col in TEST_CLASS_COLORS.items():
                legend_elements.append(Line2D([0], [0], marker='o', color='w', label=f'{CLASS_NAMES[lbl]}',
                                            markerfacecolor=col, markersize=8))

            ax.legend(handles=legend_elements, loc='upper right', fontsize='small')
            ax.set_xlabel("Time Step (Sample Index)")

            plt.tight_layout(rect=[0, 0.03, 1, 0.90])
            plt.show()

    except FileNotFoundError as e: 
        print(f"Error: {e}. Check data directory path.")
    except ValueError as e: 
        print(f"ValueError: {e}.")
    except ImportError as e: 
        print(f"ImportError: {e}. Ensure required libraries are installed (pandas, torch, matplotlib, numpy).")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()