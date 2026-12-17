import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .common import transformData


transform = transformData()


def train_dataloader(args):
    return DataLoader(
        HDF5PETDataset(args.data_dir, mode='train', modality_list=["PET"]),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_worker,
        pin_memory=True,
    )


def test_dataloader(args):
    return DataLoader(
        HDF5PETDataset(args.data_dir, mode='test', modality_list=["PET"]),
        batch_size=1,
        shuffle=False,
        num_workers=args.num_worker,
        pin_memory=True,
    )


def valid_dataloader(args):
    return DataLoader(
        HDF5PETDataset(args.data_dir, mode='valid', modality_list=["PET"]),
        batch_size=1,
        shuffle=False,
        num_workers=args.num_worker,
        pin_memory=True,
    )


class HDF5PETDataset(Dataset):
    def __init__(self, path, mode='train', modality_list=["PET"], slice_radius=1):
        modes = {
            'train': ('Train_inputD50.h5', 'Train_label.h5'),
            'test': ('Test_inputD50.h5', 'Test_label.h5'),
            'valid': ('Valid_inputD50.h5', 'Valid_label.h5'),
        }
        if mode not in modes:
            raise ValueError(f"mode must be one of {list(modes.keys())}, got '{mode}'")
        in_fname, lbl_fname = modes[mode]
        self.input_path = os.path.join(path, in_fname)
        self.label_path = os.path.join(path, lbl_fname)

        self.length = None
        self.slice_radius = slice_radius
        self.modality = modality_list[0]

    def _init_file(self):
        # 在每个 worker 进程首次读取样本时延迟打开 HDF5 文件
        self.h5f_in = h5py.File(self.input_path, 'r')
        self.h5f_lbl = h5py.File(self.label_path, 'r')
        self.length = len(self.h5f_lbl['label'])

    def __len__(self):
        if self.length is None:
            with h5py.File(self.input_path, 'r') as f:
                self.length = len(f['input'])
        return self.length - 2 * self.slice_radius

    def __getitem__(self, idx):
        if not hasattr(self, 'h5f_in'):
            self._init_file()

        class_label = self.modality
        center_slice1 = self.h5f_in['input'][idx + self.slice_radius]
        prev_slice1 = self.h5f_in['input'][idx + self.slice_radius - 1]
        next_slice1 = self.h5f_in['input'][idx + self.slice_radius + 1]
        imgLQ = np.stack([prev_slice1, center_slice1, next_slice1], axis=0)

        center_slice2 = self.h5f_lbl['label'][idx + self.slice_radius]
        prev_slice2 = self.h5f_lbl['label'][idx + self.slice_radius - 1]
        next_slice2 = self.h5f_lbl['label'][idx + self.slice_radius + 1]
        imgHQ = np.stack([prev_slice2, center_slice2, next_slice2], axis=0)

        imgLQ = transform.normalize(imgLQ, self.modality)
        imgHQ = transform.normalize(imgHQ, self.modality)

        imgLQ = torch.from_numpy(imgLQ).float()
        imgHQ = torch.from_numpy(imgHQ).float()

        return imgHQ, imgLQ, class_label
