import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np

class CancerImageDataset(Dataset):
    def __init__(self, root_dir, view_transform_1, view_transform_2):
        self.root_dir = root_dir
        # Match on-disk folder names (this repo uses uppercase).
        # If you rename folders, update these class names accordingly.
        self.classes = ['BENIGN', 'CANCER']
        self.samples = []
        self.view_transform_1 = view_transform_1
        self.view_transform_2 = view_transform_2

        for label, cls in enumerate(self.classes):
            cls_dir = os.path.join(root_dir, cls)
            # List common image types directly in the class directory
            for fname in os.listdir(cls_dir):
                lower = fname.lower()
                if lower.endswith(('.bmp', '.png', '.jpg', '.jpeg', '.tif', '.tiff')):
                    file_path = os.path.join(cls_dir, fname)
                    # Wrap path in a list to be compatible with your existing __getitem__ logic
                    self.samples.append(([file_path], label))


    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        slices, label = self.samples[idx]
        chosen_slice = random.choice(slices)
        image = Image.open(chosen_slice).convert('L')

        v1 = self.view_transform_1(image)
        v2 = self.view_transform_2(image)

        return v1, v2, torch.tensor(label)
