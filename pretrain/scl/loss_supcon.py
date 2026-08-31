import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.07, normalize: bool = True, eps: float = 1e-12):
        super().__init__()
        self.temperature = float(temperature)
        self.normalize = bool(normalize)
        self.eps = float(eps)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: Tensor (B, V, D)
            labels:   Tensor (B,)
        Returns:
            scalar loss
        """
        if features.ndim != 3:
            raise ValueError(f"features must be (B,V,D), got shape={tuple(features.shape)}")
        if labels.ndim != 1:
            labels = labels.view(-1)

        device = features.device
        B, V, D = features.shape

        if labels.shape[0] != B:
            raise ValueError(f"labels has {labels.shape[0]} items but features has B={B}")

        # Normalize features if requested
        if self.normalize:
            features = F.normalize(features, dim=-1)

        # (B,1)
        labels = labels.contiguous().view(B, 1)

        # Class equality mask (B,B): 1 if same class else 0
        class_mask = torch.eq(labels, labels.T).float().to(device)

        # Flatten views -> (B*V, D)
        contrast_features = features.reshape(B * V, D)

        # Similarity logits (B*V, B*V)
        logits = torch.matmul(contrast_features, contrast_features.T) / self.temperature

        # Numerical stability
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()

        # Build positive mask for view-expanded matrix: (B*V, B*V)
        # Repeat each sample's class row/col for each view
        pos_mask = class_mask.repeat_interleave(V, dim=0).repeat_interleave(V, dim=1)

        # Exclude self-contrast (diagonal)
        logits_mask = torch.ones_like(pos_mask, device=device)
        logits_mask.fill_(1.0)
        logits_mask = logits_mask - torch.eye(B * V, device=device)
        pos_mask = pos_mask * logits_mask

        # Log-softmax over columns (excluding self)
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + self.eps)

        # Average log-likelihood over positives for each anchor
        pos_count = pos_mask.sum(dim=1)  # (B*V,)
        loss_per_anchor = -(pos_mask * log_prob).sum(dim=1) / (pos_count + self.eps)

        # Only anchors with at least one positive are valid
        valid = pos_count > 0
        if valid.sum() == 0:
            # No positives in batch; return 0 (or raise). Returning 0 is safer for training loops.
            return torch.zeros((), device=device, dtype=features.dtype)

        return loss_per_anchor[valid].mean()


# ------------------------------------------------------------
# Unit Test
# ------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    B, V, D = 8, 4, 16
    feats = torch.randn(B, V, D)
    # Make at least two samples per class
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long)
    loss_fn = SupConLoss(temperature=0.07, normalize=True)
    loss = loss_fn(feats, labels)
    print("SupCon loss:", float(loss))
    assert torch.isfinite(loss), "Loss is not finite!"
    print("SupConLoss unit test passed.")
