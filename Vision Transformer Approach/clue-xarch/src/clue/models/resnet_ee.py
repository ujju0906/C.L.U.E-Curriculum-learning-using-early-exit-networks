"""Friend's EarlyExitResNet18, ported verbatim from curriculum_early_exit_exp_2-2.ipynb (cell 5).

Do not change the logic. Returns a list of 4 exit logits, shallowest first.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                       nn.BatchNorm2d(cout))

    def forward(self, x):
        o = F.relu(self.bn1(self.conv1(x)))
        o = self.bn2(self.conv2(o))
        return F.relu(o + self.short(x))


class ExitHead(nn.Module):
    """Deliberately cheap: pool + linear, so FLOPs savings come from skipped backbone, not the head."""

    def __init__(self, cin, ncls):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, ncls)

    def forward(self, x):
        return self.fc(torch.flatten(self.pool(x), 1))


class EarlyExitResNet18(nn.Module):
    def __init__(self, ncls=10):
        super().__init__()
        # CIFAR stem: 3x3, stride 1, no maxpool
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.layer1 = nn.Sequential(BasicBlock(64, 64, 1), BasicBlock(64, 64))     # 64 x 32 x 32
        self.layer2 = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128))  # 128 x 16 x 16
        self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256))  # 256 x 8 x 8
        self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512))  # 512 x 4 x 4
        self.exit1 = ExitHead(64, ncls)
        self.exit2 = ExitHead(128, ncls)
        self.exit3 = ExitHead(256, ncls)
        self.exit4 = ExitHead(512, ncls)  # final

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); e1 = self.exit1(x)
        x = self.layer2(x); e2 = self.exit2(x)
        x = self.layer3(x); e3 = self.exit3(x)
        x = self.layer4(x); e4 = self.exit4(x)
        return [e1, e2, e3, e4]
