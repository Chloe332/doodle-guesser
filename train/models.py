"""Step 2 - The three models we compare.

  logreg : logistic regression on raw pixels (a single Linear 784 -> 30). Baseline.
  tiny   : ~97k-parameter CNN. This is the one deployed to the browser.
  wide   : same CNN with doubled channels (~4x the parameters).

Global average pooling at the end means there is no large fully connected layer,
which is what keeps the CNNs so small.
"""
import torch.nn as nn


def conv_block(c_in, c_out, pool):
    layers = [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return layers


class DoodleCNN(nn.Module):
    def __init__(self, n_classes=30, width=32):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            *conv_block(1, w, pool=True),           # 28 -> 14
            *conv_block(w, 2 * w, pool=True),       # 14 -> 7
            *conv_block(2 * w, 4 * w, pool=False),  # 7x7
            nn.AdaptiveAvgPool2d(1),                # global average pool -> 4w
            nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * w, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


class LogReg(nn.Module):
    def __init__(self, n_classes=30):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, n_classes))

    def forward(self, x):
        return self.net(x)


def build(name, n_classes=30):
    if name == "logreg":
        return LogReg(n_classes)
    if name == "tiny":
        return DoodleCNN(n_classes, width=32)
    if name == "wide":
        return DoodleCNN(n_classes, width=64)
    raise ValueError(name)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    for name in ("logreg", "tiny", "wide"):
        print(f"{name:7s} {n_params(build(name)):>9,d} params")
