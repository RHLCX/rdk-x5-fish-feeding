"""
RDK X5 边缘部署专用轻量化音视频双模态四分类模型
AVEdgeLiteNet

设计原则:
- 仅使用 Conv2d, BatchNorm2d, ReLU/ReLU6, AvgPool2d, AdaptiveAvgPool2d,
  Linear, Dropout, torch.mean, torch.cat 等基础算子
- 不使用 torchvision 预训练模型，避免复杂依赖和 ONNX/BPU 不确定性
- DepthwiseSeparableConv 降低参数量和计算量
- 固定输入尺寸，无动态 shape
- 视频帧独立 CNN 特征提取 + 时间维度 mean pooling
- 简单 cat 融合 + 全连接分类头
- 如双输入 ONNX 导出遇阻，可拆分为 video_branch.onnx / audio_branch.onnx /
  fusion_head.onnx 三个子图，或视频分支 BPU + 音频/融合 CPU 分级部署
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):
    """
    深度可分离卷积：depthwise (分组卷积，groups=in_channels) + pointwise (1x1)

    相比标准卷积，参数量约为：
        depthwise:  C * 3 * 3 = 9C
        pointwise:  C * C * 1 * 1 = C^2
        总计: 9C + C^2 ≈ C^2 (远小于 C^2 * 9)

    标准卷积: C_in * C_out * 3 * 3 = 9 * C_in * C_out
    """

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, stride=stride,
            padding=1, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class VideoBranchEdgeLite(nn.Module):
    """
    视频分支：输入 [B, 8, 3, 224, 224]
    - 将 8 帧 reshape 为 [B*8, 3, 224, 224]，每帧独立通过轻量 CNN
    - 每帧输出特征维度 128
    - 再 reshape 回 [B, 8, 128]，时间维度做 mean pooling
    - 输出 video_feature: [B, 128]

    不使用 3D CNN / LSTM / Transformer / 注意力机制
    """

    def __init__(self, num_frames=8, video_feature_dim=128):
        super().__init__()
        self.num_frames = num_frames
        self.video_feature_dim = video_feature_dim

        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU6(inplace=True),
        )

        self.layer1 = DepthwiseSeparableConv(16, 32, stride=2)
        self.layer2 = DepthwiseSeparableConv(32, 64, stride=2)
        self.layer3 = DepthwiseSeparableConv(64, 96, stride=2)
        self.layer4 = DepthwiseSeparableConv(96, 128, stride=2)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Linear(128, video_feature_dim)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)

        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.pool(x)
        x = x.view(x.size(0), -1)

        x = self.fc(x)

        x = x.view(B, T, self.video_feature_dim)
        x = x.mean(dim=1)

        return x


class AudioBranchEdgeLite(nn.Module):
    """
    音频分支：输入 [B, 1, 128, 128] (Mel 频谱图)
    - 通过轻量 CNN 提取特征
    - 输出 audio_feature: [B, 128]

    不使用 torchaudio.models / 预训练模型
    """

    def __init__(self, audio_feature_dim=128):
        super().__init__()
        self.audio_feature_dim = audio_feature_dim

        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU6(inplace=True),
        )

        self.layer1 = DepthwiseSeparableConv(16, 32, stride=2)
        self.layer2 = DepthwiseSeparableConv(32, 64, stride=2)
        self.layer3 = DepthwiseSeparableConv(64, 96, stride=2)
        self.layer4 = DepthwiseSeparableConv(96, 128, stride=2)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Linear(128, audio_feature_dim)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.pool(x)
        x = x.view(x.size(0), -1)

        x = self.fc(x)
        return x


class FusionHead(nn.Module):
    """
    融合头：视频特征 + 音频特征 cat 后接全连接分类头
    输出 logits: [B, 4]
    """

    def __init__(self, video_feature_dim=128, audio_feature_dim=128,
                 fusion_dim=128, num_classes=4, dropout=0.2):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(video_feature_dim + audio_feature_dim, fusion_dim),
            nn.ReLU6(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, num_classes),
        )

    def forward(self, video_feature, audio_feature):
        fused = torch.cat([video_feature, audio_feature], dim=1)
        logits = self.fusion(fused)
        return logits


class AVEdgeLiteNet(nn.Module):
    """
    音视频双模态轻量化模型 (RDK X5 边缘部署专用)

    输入:
        video: [B, 8, 3, 224, 224]   8帧 RGB 图像
        audio: [B, 1, 128, 128]      Mel 频谱图

    输出:
        return_features=False: logits [B, 4]
        return_features=True:  (logits, video_feature, audio_feature, fused_feature)
    """

    def __init__(self, num_frames=8, video_feature_dim=128, audio_feature_dim=128,
                 fusion_dim=128, num_classes=4, dropout=0.2):
        super().__init__()
        self.video_branch = VideoBranchEdgeLite(num_frames, video_feature_dim)
        self.audio_branch = AudioBranchEdgeLite(audio_feature_dim)
        self.fusion_head = FusionHead(
            video_feature_dim, audio_feature_dim, fusion_dim, num_classes, dropout
        )
        self.video_feature_dim = video_feature_dim
        self.audio_feature_dim = audio_feature_dim

    def forward(self, video, audio, return_features=False):
        video_feature = self.video_branch(video)
        audio_feature = self.audio_branch(audio)

        fused = torch.cat([video_feature, audio_feature], dim=1)
        logits = self.fusion_head(video_feature, audio_feature)

        if return_features:
            return logits, video_feature, audio_feature, fused
        return logits


def create_model(num_frames=8, video_feature_dim=128, audio_feature_dim=128,
                 fusion_dim=128, num_classes=4, dropout=0.2):
    """
    创建 AVEdgeLiteNet 模型实例

    参数:
        num_frames:       视频帧数，默认 8
        video_feature_dim: 视频分支输出维度，默认 128
        audio_feature_dim: 音频分支输出维度，默认 128
        fusion_dim:        融合层维度，默认 128
        num_classes:       分类类别数，默认 4
        dropout:           Dropout 概率，默认 0.2

    返回:
        model: AVEdgeLiteNet 实例
    """
    model = AVEdgeLiteNet(
        num_frames=num_frames,
        video_feature_dim=video_feature_dim,
        audio_feature_dim=audio_feature_dim,
        fusion_dim=fusion_dim,
        num_classes=num_classes,
        dropout=dropout,
    )
    return model


def count_parameters(model):
    """
    统计模型可训练参数量

    返回:
        total: int, 总参数量
    """
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total


if __name__ == "__main__":
    print("=" * 60)
    print("AVEdgeLiteNet 模型前向传播测试")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    model = create_model().to(device)
    model.eval()

    video = torch.randn(2, 8, 3, 224, 224).to(device)
    audio = torch.randn(2, 1, 128, 128).to(device)

    print(f"\n输入 video shape: {list(video.shape)}")
    print(f"输入 audio shape: {list(audio.shape)}")

    with torch.no_grad():
        logits, video_feat, audio_feat, fused = model(video, audio, return_features=True)

    print(f"\n输出 logits shape:  {list(logits.shape)}")
    print(f"video_feature shape: {list(video_feat.shape)}")
    print(f"audio_feature shape: {list(audio_feat.shape)}")
    print(f"fused_feature shape: {list(fused.shape)}")

    total_params = count_parameters(model)
    param_mb = total_params * 4 / (1024 * 1024)

    print(f"\n可训练参数量: {total_params:,}")
    print(f"模型大小估算: {param_mb:.2f} MB")

    assert list(logits.shape) == [2, 4], f"logits shape 应为 [2, 4]，实际为 {list(logits.shape)}"
    print("\nlogits shape 验证通过: [2, 4]")
    print("\n" + "=" * 60)
    print("测试完成，所有 shape 正确")
    print("=" * 60)


