"""Convolutional autoencoder baseline (reconstruction-based anomaly detection).

Train to reconstruct normal images; at test time, pixels the model reconstructs
badly are flagged as anomalous. Known weakness (which this baseline is here to
show): autoencoders generalise well enough to also reconstruct many defects, so
the reconstruction error does not separate them clearly.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur
from tqdm import tqdm


def _down(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 4, 2, 1), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2, True))


def _up(cin, cout):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.BatchNorm2d(cout), nn.ReLU(True))


class ConvAutoencoder(nn.Module):
    """224x224x3 -> 7x7xlatent -> 224x224x3"""

    def __init__(self, latent=128):
        super().__init__()
        self.encoder = nn.Sequential(
            _down(3, 32), _down(32, 64), _down(64, 128), _down(128, 256), _down(256, 256),
            nn.Conv2d(256, latent, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent, 256, 1), nn.ReLU(True),
            _up(256, 256), _up(256, 128), _up(128, 64), _up(64, 32),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class AutoencoderDetector:
    def __init__(self, latent=128, epochs=100, lr=1e-3, blur_sigma=4.0, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ConvAutoencoder(latent).to(self.device)
        self.epochs, self.lr, self.blur_sigma = epochs, lr, blur_sigma

    def fit(self, loader):
        # Decode + resize the images ONCE and keep them on the GPU. Re-reading the
        # 1024px PNGs every epoch was the bottleneck (~17 s/epoch on Windows).
        data = torch.cat([b["image"] for b in loader]).to(self.device)
        bs = loader.batch_size or 8

        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        self.model.train()
        last = None
        for _ in tqdm(range(self.epochs), desc="training AE", leave=False):
            total, n = 0.0, 0
            for idx in torch.randperm(len(data), device=self.device).split(bs):
                x = data[idx]
                loss = F.mse_loss(self.model(x), x)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(x)
                n += len(x)
            sched.step()
            last = total / n
        self.model.eval()
        return {"final_train_mse": last}

    @torch.no_grad()
    def predict(self, images):
        x = images.to(self.device)
        err = ((self.model(x) - x) ** 2).mean(dim=1, keepdim=True)  # (B,1,H,W)
        if self.blur_sigma > 0:
            ksize = 2 * int(4 * self.blur_sigma + 0.5) + 1
            err = gaussian_blur(err, kernel_size=ksize, sigma=self.blur_sigma)
        maps = err[:, 0]
        return maps.flatten(1).max(dim=1).values.cpu(), maps.cpu()
