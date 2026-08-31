import os
import glob
import random
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import Dataset

import torchvision.transforms.functional as TF
from torchvision.transforms import RandomResizedCrop

from augments_rgbm import augment_skeleton

class ContrastiveMultimodalDataset(Dataset):

    def __init__(
        self,
        data_dir,
        index_csv=None,
        exclude_transition=True,
        modalities=("rgb", "motion"),
        img_size=224,
        clip_len=16,
        crop_scale=(0.2, 1.0),
        jitter_p=0.8,
        jitter_strength=0.8,
        hue_strength=0.2,
        debug=False,
        debug_every=1,
    ):
        all_files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))

        if index_csv is not None:
            meta = pd.read_csv(index_csv)

            if exclude_transition:
                meta = meta[meta["label"] != "Transition"]

            keep_ids = set(meta["clip_id"].astype(str).tolist())

            self.files = [
                f for f in all_files
                if Path(f).stem in keep_ids
            ]
        else:
            self.files = all_files
        self.modalities = modalities
        self.clip_len = clip_len
        self.img_size = img_size

        self.crop_scale = tuple(crop_scale)
        self.jitter_p = float(jitter_p)
        self.jitter_strength = float(jitter_strength)
        self.hue_strength = float(hue_strength)

        # Safety guard
        assert 0 < self.crop_scale[0] <= self.crop_scale[1] <= 1.0, f"bad crop_scale={self.crop_scale}"

        self.debug = debug
        self.debug_every = max(int(debug_every), 1)

        if len(self.files) == 0:
            print(f"Error: No .npz files found in {data_dir}")

    def __len__(self):
        return len(self.files)

    def _apply_temporal_transform(self, clip_tchw):
        i, j, h, w = RandomResizedCrop.get_params(
            TF.to_pil_image(clip_tchw[0]),
            scale=self.crop_scale,
            ratio=(0.75, 1.3333),
        )

        do_flip = random.random() < 0.5
        do_jitter = random.random() < self.jitter_p

        if do_jitter:
            s = self.jitter_strength
            brightness = 1.0 + (random.random() * 2 - 1) * s
            contrast   = 1.0 + (random.random() * 2 - 1) * s
            saturation = 1.0 + (random.random() * 2 - 1) * s
            hue        = (random.random() * 2 - 1) * self.hue_strength
        else:
            brightness = contrast = saturation = 1.0
            hue = 0.0

        out = []
        for t in range(clip_tchw.shape[0]):
            x = clip_tchw[t]
            x = TF.resized_crop(x, i, j, h, w, (self.img_size, self.img_size))

            if do_flip:
                x = TF.hflip(x)

            if do_jitter:
                x = TF.adjust_brightness(x, brightness)
                x = TF.adjust_contrast(x, contrast)
                x = TF.adjust_saturation(x, saturation)
                if hue != 0.0:
                    x = TF.adjust_hue(x, hue)

            x = TF.normalize(
                x,
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )
            out.append(x)

        return torch.stack(out, dim=0)

    def __getitem__(self, idx):
        if len(self.files) == 0:
            return None

        max_tries = 5
        for attempt in range(max_tries):
            j = (idx + attempt) % len(self.files)
            path = self.files[j]

            try:
                output = {}

                with np.load(path) as data_dict:

                    if "rgb" in self.modalities and "rgb" in data_dict:
                        rgb_raw = (
                            torch.from_numpy(data_dict["rgb"])
                            .permute(0, 3, 1, 2)
                            .float()
                            / 255.0
                        )
                        rgb_raw = rgb_raw[: self.clip_len]
                        if rgb_raw.shape[0] == 0:
                            raise ValueError("RGB has zero frames after trimming")

                        v1 = self._apply_temporal_transform(rgb_raw)
                        v2 = self._apply_temporal_transform(rgb_raw)

                        center = v1.shape[0] // 2

                        if self.debug and (j % self.debug_every == 0):
                            with torch.no_grad():
                                diff = torch.abs(v1[center] - v2[center]).sum().item()
                                print(
                                    f"[RGB] diff={diff:.2f} "
                                    f"{'Pass' if diff > 0 else 'Fail'} | "
                                    f"file={os.path.basename(path)}"
                                )

                        output["rgb"] = (v1[center], v2[center])

                    if "motion" in self.modalities and "motion" in data_dict:
                        mot_raw = torch.from_numpy(data_dict["motion"]).float()
                        mot_raw = mot_raw[: self.clip_len]
                        if mot_raw.shape[0] == 0:
                            raise ValueError("Motion has zero frames after trimming")

                        m1 = augment_skeleton(mot_raw, clip_len=self.clip_len, train=True)
                        m2 = augment_skeleton(mot_raw, clip_len=self.clip_len, train=True)

                        if self.debug and (j % self.debug_every == 0):
                            with torch.no_grad():
                                diff = torch.abs(m1 - m2).sum().item()
                                print(
                                    f"[MOTION] diff={diff:.2f} "
                                    f"{'Pass' if diff > 0 else 'Fail'} | "
                                    f"file={os.path.basename(path)}"
                                )

                        output["motion"] = (m1, m2)

                if len(output) == 0:
                    raise ValueError(f"No requested modalities found in: {path}")

                return output

            except Exception as e:
                print(
                    f"Warning: Skipping {path} "
                    f"(try {attempt+1}/{max_tries}) due to error: {e}"
                )
                continue

        return None

def unified_collate_fn(batch):
    batch = [b for b in batch if b is not None and len(b) > 0]
    if not batch:
        return {}

    collated = {}
    for k in batch[0].keys():
        v1 = torch.stack([item[k][0] for item in batch], dim=0)
        v2 = torch.stack([item[k][1] for item in batch], dim=0)
        collated[k] = (v1, v2)

    return collated
