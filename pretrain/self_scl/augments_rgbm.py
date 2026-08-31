import torch
import random
from torchvision import transforms

def get_baseline_rgb_transforms(img_size, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.Normalize(mean=mean, std=std)
    ])

def augment_skeleton(
    skel_tjc, clip_len=16, num_joints=32, root=0,
    motion_unit_scale=100.0, train=True, noise_std=0.005
):
    if not torch.is_tensor(skel_tjc):
        skel_tjc = torch.from_numpy(skel_tjc)
    motion = skel_tjc.to(torch.float32)

    # 1) Scale: cm -> meters
    motion = motion / motion_unit_scale

    # 2) Root-centering
    root_pos = motion[:, root:root+1, :]
    motion = motion - root_pos

    if train:
        # 3a) Temporal masking — randomly zero out 1-3 frames
        num_mask = random.randint(1, 3)
        mask_idx = random.sample(range(clip_len), k=num_mask)
        motion = motion.clone()
        motion[mask_idx] = 0.0

        # 3b) Random Y-axis rotation — simulates different camera/viewer angles
        angle = random.uniform(-30, 30) * (3.14159 / 180)
        cos_a = torch.tensor(angle).cos()
        sin_a = torch.tensor(angle).sin()
        rot = torch.tensor([
            [ cos_a, 0, sin_a],
            [     0, 1,     0],
            [-sin_a, 0, cos_a],
        ], dtype=torch.float32)
        motion = motion @ rot.T  # (T, 32, 3)

        # 3c) Random scale — simulates different body sizes
        scale = random.uniform(0.85, 1.15)
        motion = motion * scale

        # 3d) Joint dropout — randomly zero out a few joints
        if random.random() < 0.3:
            drop_joints = random.sample(
                range(num_joints), k=random.randint(1, 4)
            )
            motion[:, drop_joints, :] = 0.0

        # 3e) Temporal flip — reversed motion as augmentation
        if random.random() < 0.3:
            motion = motion.flip(0)

    # 4) Velocity
    vel = torch.zeros_like(motion)
    vel[1:] = motion[1:] - motion[:-1]
    vel[0] = vel[1]

    # 5) Concat pos+vel -> (T, 192)
    combined = torch.cat([motion, vel], dim=2)
    T = combined.shape[0]
    combined = combined.reshape(T, num_joints * 6)

    # 6) Pad/crop
    if T < clip_len:
        pad = torch.zeros((clip_len - T, 192), dtype=combined.dtype)
        combined = torch.cat([combined, pad], dim=0)
    else:
        combined = combined[:clip_len]

    # 7) (T, 192) -> (192, T)
    x = combined.permute(1, 0).contiguous()

    # 8) Small noise on top
    if train and noise_std > 0:
        x = x + torch.randn_like(x) * noise_std

    return x

if __name__ == "__main__":
    print("Running augmentation module sanity check...")

    tfm = get_baseline_rgb_transforms(112)
    img = torch.rand(3, 224, 224)
    print(f"RGB Shape: {tfm(img).shape}")
    
    skel = torch.randn(20, 32, 3) 
    out = augment_skeleton(skel, train=True)
    print(f"Motion Shape: {out.shape}")