import torch.nn as nn
import torch.nn.functional as F


class LeNet(nn.Module):
    def __init__(self, num_classes=10, channels=1, image_size=28):
        super(LeNet, self).__init__()
        self.conv1 = nn.Conv2d(channels, 6, kernel_size=5)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        side = ((image_size - 4) // 2 - 4) // 2
        self.fc1 = nn.Linear(16 * side * side, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.maxpool1(F.relu(self.conv1(x)))
        x = self.maxpool2(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        features = x
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        # Logits: no ReLU here, negative logits are needed by the softmax.
        y = self.fc3(x)

        return y, features

    @property
    def name(self):
        return ('lenet')
