"""Classifier architectures and the conditional DCGAN baseline."""

import torch
from torch import nn
from torchvision import models

from .data import CLASSES


class ResViT(nn.Module):
    """Adaptation of Zhou et al. with attention across two modality tokens."""

    def __init__(self, pretrained):
        super().__init__()
        self.cnn = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        self.cnn.fc = nn.Identity()
        self.vit = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT if pretrained else None)
        self.vit.heads = nn.Identity()
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(2048, 128, 1),
                                nn.ReLU(), nn.Conv2d(128, 2048, 1), nn.Sigmoid())
        self.cnn_projection = nn.Linear(2048, 768)
        self.fused_projection = nn.Linear(1536, 768)
        self.attention = nn.MultiheadAttention(768, 8, batch_first=True)
        self.align_norm = nn.LayerNorm(768)
        self.alignment = nn.MultiheadAttention(768, 8, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.2), nn.Linear(768, len(CLASSES)))

    def forward(self, x):
        cnn = self.cnn
        local = cnn.layer4(cnn.layer3(cnn.layer2(cnn.layer1(cnn.maxpool(cnn.relu(cnn.bn1(cnn.conv1(x))))))))
        local = self.cnn_projection((local * self.se(local)).mean(dim=(2, 3)))

        vit = self.vit
        tokens = vit.conv_proj(x).flatten(2).transpose(1, 2)
        tokens = torch.cat((vit.class_token.expand(x.shape[0], -1, -1), tokens), dim=1)
        tokens = vit.encoder.dropout(tokens + vit.encoder.pos_embedding)
        features = []
        for index, layer in enumerate(vit.encoder.layers, 1):
            tokens = layer(tokens)
            if index in (6, 9, 12):
                features.append(vit.encoder.ln(tokens[:, 0]))
        global_features = torch.stack(features).mean(dim=0)
        context = self.fused_projection(torch.cat((local, global_features), dim=1))
        pair = torch.stack((local, global_features), dim=1) + context[:, None]
        pair = pair + self.attention(pair, pair, pair, need_weights=False)[0]
        normalized = self.align_norm(pair)
        pair = pair + self.alignment(normalized, normalized, normalized, need_weights=False)[0]
        return self.head(pair.mean(dim=1))

    def backbones(self):
        return (self.cnn, self.vit)

    def cam_layer(self):
        return self.cnn.layer4


class ConvNeXt(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        self.net = models.convnext_tiny(
            weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        )
        features = self.net.classifier[2].in_features
        self.net.classifier[2] = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(features, 512), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(512, len(CLASSES)),
        )

    def forward(self, image):
        return self.net(image)

    def backbones(self):
        return (self.net.features,)

    def cam_layer(self):
        return self.net.features[-1]


def classifier(name, pretrained=True):
    return {"convnext": ConvNeXt, "resvit": ResViT}[name](pretrained)


class Generator(nn.Module):
    def __init__(self, resolution=128):
        super().__init__()
        self.embed = nn.Embedding(len(CLASSES), len(CLASSES))
        layers = [nn.ConvTranspose2d(100 + len(CLASSES), 512, 4, bias=False),
                  nn.BatchNorm2d(512), nn.ReLU()]
        channels = [512, 256, 128, 64, 32] + ([16] if resolution == 128 else [])
        for previous, current in zip(channels[:-2], channels[1:-1]):
            layers += [nn.ConvTranspose2d(previous, current, 4, 2, 1, bias=False),
                       nn.BatchNorm2d(current), nn.ReLU()]
        layers += [nn.ConvTranspose2d(channels[-2], 3, 4, 2, 1), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, noise, labels):
        return self.net(torch.cat((noise, self.embed(labels)), dim=1)[:, :, None, None])


class Discriminator(nn.Module):
    def __init__(self, resolution=128):
        super().__init__()
        self.embed = nn.Embedding(len(CLASSES), len(CLASSES))
        channels = [3 + len(CLASSES), 32, 64, 128, 256] + ([512] if resolution == 128 else [])
        layers = []
        for index, (previous, current) in enumerate(zip(channels, channels[1:])):
            layers.append(nn.Conv2d(previous, current, 4, 2, 1))
            if index:
                layers.append(nn.BatchNorm2d(current))
            layers.append(nn.LeakyReLU(0.2))
        self.net = nn.Sequential(*layers, nn.Conv2d(channels[-1], 1, 4))

    def forward(self, image, labels):
        embed = self.embed(labels)[:, :, None, None].expand(-1, -1, *image.shape[-2:])
        return self.net(torch.cat((image, embed), dim=1)).flatten()
