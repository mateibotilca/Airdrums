import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        return x


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()
        self.maxpool_conv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super(Up, self).__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class AdaptedUNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=1, bilinear=True):
        super(AdaptedUNet, self).__init__()
        self.filters = [16, 32, 64, 128]

        # Encoder
        self.inc = DoubleConv(n_channels, self.filters[0])
        self.down1 = Down(self.filters[0], self.filters[1])
        self.down2 = Down(self.filters[1], self.filters[2])
        self.down3 = Down(self.filters[2], self.filters[3])

        # Decoder 
        self.up1 = Up(self.filters[3] + self.filters[2], self.filters[2], bilinear)
        self.up2 = Up(self.filters[2] + self.filters[1], self.filters[1], bilinear)
        self.up3 = Up(self.filters[1] + self.filters[0], self.filters[0], bilinear)

        # Ieșire
        self.outc = OutConv(self.filters[0], n_classes)

    def forward(self, x):
        x1 = self.inc(x)  # [16]
        x2 = self.down1(x1)  # [32]
        x3 = self.down2(x2)  # [64]
        x4 = self.down3(x3)  # [128]
        x = self.up1(x4, x3)  # [64]
        x = self.up2(x, x2)  # [32]
        x = self.up3(x, x1)  # [16]
        logits = self.outc(x)
        return logits
