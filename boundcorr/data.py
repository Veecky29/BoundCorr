"""LTSF-style datasets (ETT fixed borders; Custom 0.7/0.1/0.2). drop_last=False."""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


class Dataset_ETT_hour(Dataset):
    def __init__(
        self,
        root_path: str,
        flag: str = "train",
        size: Optional[list] = None,
        features: str = "M",
        data_path: str = "ETTh1.csv",
        target: str = "OT",
        scale: bool = True,
        points_per_hour: int = 1,
    ):
        if size is None:
            size = [720, 0, 96]
        self.seq_len, self.label_len, self.pred_len = size
        assert flag in ("train", "val", "test")
        self.set_type = {"train": 0, "val": 1, "test": 2}[flag]
        self.features = features
        self.target = target
        self.scale = scale
        self.root_path = root_path
        self.data_path = data_path
        self.points_per_hour = points_per_hour
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))
        pph = self.points_per_hour
        border1s = [
            0,
            12 * 30 * 24 * pph - self.seq_len,
            12 * 30 * 24 * pph + 4 * 30 * 24 * pph - self.seq_len,
        ]
        border2s = [
            12 * 30 * 24 * pph,
            12 * 30 * 24 * pph + 4 * 30 * 24 * pph,
            12 * 30 * 24 * pph + 8 * 30 * 24 * pph,
        ]
        border1, border2 = border1s[self.set_type], border2s[self.set_type]

        if self.features in ("M", "MS"):
            df_data = df_raw[df_raw.columns[1:]]
        else:
            df_data = df_raw[[self.target]]

        if self.scale:
            train = df_data[border1s[0] : border2s[0]]
            self.scaler.fit(train.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.n_features = self.data_x.shape[1]

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len
        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        return seq_x.astype(np.float32), seq_y.astype(np.float32)

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1


class Dataset_Custom(Dataset):
    def __init__(
        self,
        root_path: str,
        flag: str = "train",
        size: Optional[list] = None,
        features: str = "M",
        data_path: str = "traffic.csv",
        target: str = "OT",
        scale: bool = True,
    ):
        if size is None:
            size = [720, 0, 96]
        self.seq_len, self.label_len, self.pred_len = size
        assert flag in ("train", "val", "test")
        self.set_type = {"train": 0, "val": 1, "test": 2}[flag]
        self.features = features
        self.target = target
        self.scale = scale
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))
        cols = list(df_raw.columns)
        # last non-date col as target if OT missing
        if self.target not in cols:
            self.target = cols[-1]
        cols.remove(self.target)
        if "date" in cols:
            cols.remove("date")
            df_raw = df_raw[["date"] + cols + [self.target]]
        else:
            df_raw = df_raw[cols + [self.target]]

        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1, border2 = border1s[self.set_type], border2s[self.set_type]

        if self.features in ("M", "MS"):
            df_data = df_raw[df_raw.columns[1:]] if "date" in df_raw.columns else df_raw
        else:
            df_data = df_raw[[self.target]]

        if self.scale:
            train = df_data[border1s[0] : border2s[0]]
            self.scaler.fit(train.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.n_features = self.data_x.shape[1]

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len
        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        return seq_x.astype(np.float32), seq_y.astype(np.float32)

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1


def get_dataset(
    name: str,
    root: str,
    flag: str,
    seq_len: int = 720,
    pred_len: int = 96,
    features: str = "M",
):
    size = [seq_len, 0, pred_len]
    name = name.lower()
    if name in ("etth1", "etth2", "ettm1", "ettm2"):
        file_name = {
            "etth1": "ETTh1.csv",
            "etth2": "ETTh2.csv",
            "ettm1": "ETTm1.csv",
            "ettm2": "ETTm2.csv",
        }[name]
        return Dataset_ETT_hour(
            root_path=os.path.join(root, "ETT-small"),
            flag=flag,
            size=size,
            features=features,
            data_path=file_name,
            points_per_hour=4 if name.startswith("ettm") else 1,
        )
    if name == "traffic":
        return Dataset_Custom(
            root_path=os.path.join(root, "traffic"),
            flag=flag,
            size=size,
            features=features,
            data_path="traffic.csv",
        )
    if name in ("exchange", "exchange_rate"):
        return Dataset_Custom(
            root_path=os.path.join(root, "exchange_rate"),
            flag=flag,
            size=size,
            features=features,
            data_path="exchange_rate.csv",
        )
    if name in ("electricity", "ecl"):
        return Dataset_Custom(
            root_path=os.path.join(root, "electricity"),
            flag=flag,
            size=size,
            features=features,
            data_path="electricity.csv",
        )
    raise ValueError(f"Unknown dataset {name}")


def get_loaders(
    name: str,
    root: str,
    seq_len: int = 720,
    pred_len: int = 96,
    batch_size: int = 32,
    features: str = "M",
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    train = get_dataset(name, root, "train", seq_len, pred_len, features)
    val = get_dataset(name, root, "val", seq_len, pred_len, features)
    test = get_dataset(name, root, "test", seq_len, pred_len, features)
    n_features = train.n_features
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=num_workers)
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, n_features
