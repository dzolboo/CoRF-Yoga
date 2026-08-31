import torch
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

    # 3) Velocity
    vel = torch.zeros_like(motion)
    vel[1:] = motion[1:] - motion[:-1]
    vel[0] = vel[1] # Smoothing start

    # 4) Concat pos+vel -> (T, 192)
    combined = torch.cat([motion, vel], dim=2)
    T = combined.shape[0]
    combined = combined.reshape(T, num_joints * 6)

    # 5) Pad/crop
    if T < clip_len:
        pad = torch.zeros((clip_len - T, 192), dtype=combined.dtype)
        combined = torch.cat([combined, pad], dim=0)
    else:
        combined = combined[:clip_len]

    # 6) (T, 192) -> (192, T)
    x = combined.permute(1, 0).contiguous()

    # 7) Noise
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