import torch
import torch.nn as nn
import torch.nn.functional as F
import config

N_CLASSES = len(config.CLASSES)


def init_weights(layer):
    if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(layer.weight, mean=0.0, std=0.02)
    if isinstance(layer, nn.BatchNorm2d):
        nn.init.normal_(layer.weight, mean=1.0, std=0.02)
        nn.init.zeros_(layer.bias)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            # Input: noise + colour, shape (batch, 111, 1, 1)
            nn.ConvTranspose2d(config.NOISE_DIM + N_CLASSES, 1024, kernel_size=4, stride=1, padding=0),
            nn.BatchNorm2d(1024),
            nn.ReLU(),
            # Now: (batch, 1024, 4, 4)

            nn.ConvTranspose2d(1024, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            # Now: (batch, 512, 8, 8)

            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            # Now: (batch, 256, 16, 16)

            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            # Now: (batch, 128, 32, 32)

            nn.ConvTranspose2d(128, 3, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
            # Output: (batch, 3, 64, 64), pixel values between -1 and 1
        )
        self.apply(init_weights)          

    def forward(self, noise, colours):
        # colours: (batch,) numbers 0..10  ->  one-hot (batch, 11, 1, 1)
        onehot = F.one_hot(colours, N_CLASSES).float().view(-1, N_CLASSES, 1, 1)
        x = torch.cat([noise, onehot], dim=1)          # (batch, 100 + 11, 1, 1)
        return self.net(x)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            # Input: image + colour, shape (batch, 3 + 11, 64, 64)
            nn.Conv2d(3 + N_CLASSES, 128, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            # Now: (batch, 128, 32, 32)

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            # Now: (batch, 256, 16, 16)

            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
            # Now: (batch, 512, 8, 8)

            nn.Conv2d(512, 1024, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(1024),
            nn.LeakyReLU(0.2),
            # Now: (batch, 1024, 4, 4)

            nn.Flatten(),
            # Now: (batch, 16384)

            nn.Linear(1024 * 4 * 4, 1),
            nn.Sigmoid()
            # Output: (batch, 1), a probability between 0 and 1
        )
        self.apply(init_weights)          

    def forward(self, images, colours):
        # colours -> one-hot (batch, 11, 1, 1) -> 11 maps of 64 x 64
        onehot = F.one_hot(colours, N_CLASSES).float().view(-1, N_CLASSES, 1, 1)
        maps = onehot.repeat(1, 1, config.IMG_SIZE, config.IMG_SIZE)   # (batch, 11, 64, 64)
        x = torch.cat([images, maps], dim=1)                            # (batch, 3 + 11, 64, 64)
        return self.net(x)


import sys
sys.modules["model_baseline"] = sys.modules[__name__]