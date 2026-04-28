from torch.utils.data import DataLoader
from torchvision import transforms
from utils.get_dataset_image import CancerImageDataset
import torch
import numpy as np
import random

class CancerDataLoaderWrapper:
    def __init__(self, train=True, data_folder=None, val_fold=None, method=None):
        # set transforms
        self.view_transform_1 = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ])
        self.view_transform_2 = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])

        split = "train" if train else "test"
        self.dataset = CancerImageDataset(
            root_dir=f"{data_folder}/{split}",
            view_transform_1=self.view_transform_1,
            view_transform_2=self.view_transform_2
        )
        self.method = method

        # pre-load all data into memory for compatibility with original format
        self.data = {"v1": [], "v2": [], "label": []}
        for v1, v2, label in self.dataset:
            self.data["v1"].append(v1)
            self.data["v2"].append(v2)
            self.data["label"].append(label)

        for key in self.data:
            self.data[key] = torch.stack(self.data[key])
        # SMCL codepath expects 2D tensors (N, D). Flatten image tensors.
        # Dataset yields (C, H, W) per view -> stack gives (N, C, H, W).
        self.data["v1"] = self.data["v1"].view(self.data["v1"].shape[0], -1)
        self.data["v2"] = self.data["v2"].view(self.data["v2"].shape[0], -1)
        self.data["label"] = self.data["label"].view(-1)

    def get_train_data(self):
        return self.data

    def get_batch_train(self, batch_size):
        n = len(self.data["label"])
        perm = torch.randperm(n)
        self.data["v1"] = self.data["v1"][perm]
        self.data["v2"] = self.data["v2"][perm]
        self.data["label"] = self.data["label"][perm]
        return [(i, min(i + batch_size - 1, n - 1)) for i in range(0, n, batch_size)]

    def label_change(self, labels, method):
        if "SVM" in method:
            # Hinge loss expects labels in {-1, +1}
            return (labels.float() * 2.0) - 1.0
        return labels.long()

    def gen_negative_idx(self, labels):
        # For each i, pick one index j with a different class label.
        labels_np = labels.detach().cpu().numpy().tolist()
        n = len(labels_np)
        by_label = {}
        for idx, y in enumerate(labels_np):
            by_label.setdefault(int(y), []).append(idx)

        all_indices = list(range(n))
        out = []
        for i, y in enumerate(labels_np):
            y = int(y)
            # candidate negatives = all indices not in this label bucket
            neg = []
            for k, bucket in by_label.items():
                if k != y:
                    neg.extend(bucket)
            if not neg:
                # degenerate single-class batch; just choose a different index
                j = (i + 1) % n
            else:
                j = random.choice(neg)
            out.append(j)
        return torch.tensor(out, dtype=torch.long)

    def get_data_dim(self):
        return self.data["v1"].shape[1], self.data["v2"].shape[1]

    def get_out_dim(self):
        return 1 if "SVM" in self.method else 2


def get_dataset_m(train, data_folder, val_fold, method):
    return CancerDataLoaderWrapper(train=train, data_folder=data_folder, val_fold=val_fold, method=method)
