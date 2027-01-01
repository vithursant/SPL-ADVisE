import torch.nn as nn
import torch.nn.functional as F


class MagnetLeNet(nn.Module):
    """LeNet-style embedding CNN whose last layer is a linear embedding."""

    def __init__(self, emb_dim, channels=1, image_size=28):
        super(MagnetLeNet, self).__init__()
        self.emb_dim = emb_dim
        self.conv1 = nn.Conv2d(channels, 32, kernel_size=5, stride=1, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2)
        self.emb = nn.Linear(64 * (image_size // 4) ** 2, self.emb_dim)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(x.size(0), -1)
        embeddings = self.emb(x)
        norm_embeddings = F.normalize(embeddings, p=2, dim=1)

        return embeddings, norm_embeddings

    def name(self):
        return 'lenet-magnet'
