"""
论文风格音视频融合模型
参考《Multimodal Fish Feeding Intensity Assessment in Aquaculture》

包含三个模型:
1. AudioOnlyNet   - 音频单模态分类 baseline
2. VideoOnlyNet   - 视频单模态分类 baseline
3. AVCrossAttentionNet - 音视频 Cross-Attention 融合模型

设计原则:
- 仅使用 Conv2d, BatchNorm2d, ReLU, MaxPool2d, AdaptiveAvgPool2d,
  Linear, Dropout, MultiheadAttention, torch.mean, torch.cat 等基础算子
- 不依赖 torchvision 预训练模型
- Feature-level cross-attention（非复杂 patch-level Transformer）
- 快速跑通论文风格 baseline，后续可替换为 S3D / Transformer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------
# Audio Encoder
# ----------------------------------------------------------------------

class AudioEncoder(nn.Module):
    """
    音频编码器: 输入 [B, 1, H, W] Mel 频谱图，输出特征图

    内部先将 [B, 1, 128, 128] resize 到 [B, 1, 64, 128]（贴近论文输入尺寸）

    参数:
        pool_size: 自适应池化输出尺寸
                   - pool_size=(1,1) -> 用于 AudioOnlyNet，输出 [B, 256]
                   - pool_size=(4,4) -> 用于 AVCrossAttentionNet，输出 [B, 256, 4, 4]
    """

    def __init__(self, embed_dim=256, pool_size=(1, 1)):
        super().__init__()
        self.embed_dim = embed_dim
        self.pool_size = pool_size

        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, embed_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(),
        )

        self.pool = nn.AdaptiveAvgPool2d(pool_size)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.pool(x)
        return x


# ----------------------------------------------------------------------
# Video Frame Encoder
# ----------------------------------------------------------------------

class VideoFrameEncoder(nn.Module):
    """
    视频帧编码器: 输入单帧 [B, 3, 224, 224]，输出特征向量或特征图

    输出模式:
    - return_map=True:  返回特征图 [B, 256, H', W'] (用于 cross-attention)
    - return_map=False: 返回特征向量 [B, 256]   (用于 global pooling + classifier)
    """

    def __init__(self, embed_dim=256):
        super().__init__()
        self.embed_dim = embed_dim

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, embed_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x, return_map=False):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)

        if return_map:
            return x
        x = self.pool(x)
        x = x.reshape(x.size(0), -1)
        return x


# ----------------------------------------------------------------------
# AudioOnlyNet
# ----------------------------------------------------------------------

class AudioOnlyNet(nn.Module):
    """
    音频单模态分类模型

    输入:
        audio: [B, 1, 128, 128] Mel 频谱图

    内部处理:
        audio [B, 1, 128, 128]
        → AudioEncoder (内部 resize 到 [B, 1, 64, 128], pool_size=(1,1))
        → AdaptiveAvgPool2d(1) → [B, 256, 1, 1]
        → Flatten → [B, 256]
        → Linear classifier → logits [B, 4]
    """

    def __init__(self, num_classes=4, embed_dim=256):
        super().__init__()
        self.audio_encoder = AudioEncoder(embed_dim=embed_dim, pool_size=(1, 1))
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, audio):
        if audio.dim() == 3:
            audio = audio.unsqueeze(1)
        feat = self.audio_encoder(audio)
        feat = feat.reshape(feat.size(0), -1)
        logits = self.classifier(feat)
        return logits


# ----------------------------------------------------------------------
# VideoOnlyNet
# ----------------------------------------------------------------------

class VideoOnlyNet(nn.Module):
    """
    视频单模态分类模型

    输入:
        video: [B, 8, 3, 224, 224] 8 帧 RGB 图像

    内部处理:
        video [B, 8, 3, 224, 224]
        → 从 8 帧中固定取 4 帧 (index=[0, 2, 5, 7])
        → reshape [B*4, 3, 224, 224]
        → VideoFrameEncoder
        → 每帧特征 [B*4, 256]
        → reshape [B, 4, 256]
        → temporal mean pooling
        → video_feature [B, 256]
        → Linear classifier → logits [B, 4]

    论文风格: 2D CNN + temporal pooling，不使用 3D CNN / S3D
    """

    FRAME_SELECT = [0, 2, 5, 7]

    def __init__(self, num_classes=4, num_frames=8, embed_dim=256):
        super().__init__()
        self.num_frames = num_frames
        self.frame_select = self.FRAME_SELECT
        self.video_encoder = VideoFrameEncoder(embed_dim=embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, video):
        if video.dim() != 5:
            raise ValueError(
                f"Video input must be 5D [B, T, C, H, W], got shape {list(video.shape)}. "
                f"Expected [B, 8, 3, 224, 224]. "
                f"If you passed [B, 3, T, H, W] (channels-first), please transpose before calling."
            )

        B, T, C, H, W = video.shape
        if T != self.num_frames:
            raise ValueError(
                f"Expected video with {self.num_frames} frames, got {T}. "
                f"Please use --num_frames {T} when creating the model."
            )

        video_4 = video[:, self.frame_select, :, :, :]
        video_flat = video_4.reshape(B * len(self.frame_select), C, H, W)

        frame_feats = self.video_encoder(video_flat, return_map=False)
        frame_feats = frame_feats.reshape(B, len(self.frame_select), -1)
        video_feat = frame_feats.mean(dim=1)
        logits = self.classifier(video_feat)
        return logits


# ----------------------------------------------------------------------
# Cross-Attention Fusion
# ----------------------------------------------------------------------

class CrossAttentionFusion(nn.Module):
    """
    Feature-level Cross-Attention 融合

    Q = video_tokens  [B, N_v, D]
    K = audio_tokens  [B, N_a, D]
    V = audio_tokens  [B, N_a, D]

    输出: fused_feature [B, D] = mean pooling over fused tokens
    """

    def __init__(self, embed_dim=256, num_heads=4, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, video_tokens, audio_tokens):
        fused, _ = self.cross_attn(
            query=video_tokens,
            key=audio_tokens,
            value=audio_tokens,
        )
        fused = self.norm(fused + video_tokens)
        fused = self.dropout(fused)
        fused_feat = fused.mean(dim=1)
        return fused_feat


# ----------------------------------------------------------------------
# AVCrossAttentionNet
# ----------------------------------------------------------------------

class AVCrossAttentionNet(nn.Module):
    """
    音视频 Cross-Attention 融合模型

    输入:
        video: [B, 8, 3, 224, 224] 8 帧 RGB 图像
        audio: [B, 1, 128, 128]   Mel 频谱图

    内部处理:
        video [B, 8, 3, 224, 224]
        → select 4 frames [B, 4, 3, 224, 224]
        → reshape [B*4, 3, 224, 224]
        → VideoFrameEncoder (return_map=True)
        → AdaptiveAvgPool2d(4,4) → [B*4, 256, 4, 4]
        → flatten spatial → [B, 4*4*4, 256] = [B, 64, 256]

        audio [B, 1, 128, 128]
        → interpolate to [B, 1, 64, 128]
        → AudioEncoder
        → AdaptiveAvgPool2d(4,4) → [B, 256, 4, 4]
        → flatten spatial → [B, 16, 256]

        Cross-Attention:
        Q=video_tokens [B, 64, 256], K=audio_tokens [B, 16, 256], V=audio_tokens
        → fused_tokens [B, 64, 256]
        → mean pooling → [B, 256]
        → MLP classifier → logits [B, 4]

    Modality Dropout (训练时):
        - 70%: audio + video 都使用
        - 15%: audio only  → video_tokens 置零
        - 15%: video only  → audio_tokens 置零
    """

    FRAME_SELECT = [0, 2, 5, 7]

    def __init__(
        self,
        num_classes=4,
        num_frames=8,
        embed_dim=256,
        num_heads=4,
        dropout=0.3,
        use_modality_dropout=False,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.frame_select = self.FRAME_SELECT
        self.embed_dim = embed_dim
        self.use_modality_dropout = use_modality_dropout

        self.video_encoder = VideoFrameEncoder(embed_dim=embed_dim)
        self.audio_encoder = AudioEncoder(embed_dim=embed_dim, pool_size=(4, 4))
        self.cross_attn = CrossAttentionFusion(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.1,
        )
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    def _apply_modality_dropout(self, video_tokens, audio_tokens):
        if not self.training or not self.use_modality_dropout:
            return video_tokens, audio_tokens

        r = torch.rand(1).item()
        if r < 0.15:
            video_tokens = torch.zeros_like(video_tokens)
        elif r < 0.30:
            audio_tokens = torch.zeros_like(audio_tokens)
        return video_tokens, audio_tokens

    def forward(self, video, audio, debug_shape=False):
        if video.dim() != 5:
            raise ValueError(
                f"Video input must be 5D [B, T, C, H, W], got shape {list(video.shape)}. "
                f"Expected [B, 8, 3, 224, 224]."
            )
        if audio.dim() == 3:
            audio = audio.unsqueeze(1)

        if debug_shape:
            print(f"  [DEBUG] audio input shape:      {list(audio.shape)}")

        audio_resized = F.interpolate(audio, size=(64, 128), mode="bilinear", align_corners=False)

        if debug_shape:
            print(f"  [DEBUG] audio resized shape:     {list(audio_resized.shape)}")

        B, T, C, H, W = video.shape
        if T != self.num_frames:
            raise ValueError(
                f"Expected video with {self.num_frames} frames, got {T}."
            )

        video_4 = video[:, self.frame_select, :, :, :]

        if debug_shape:
            print(f"  [DEBUG] video input shape:       {list(video.shape)}")
            print(f"  [DEBUG] video_4 (4 frames) shape: {list(video_4.shape)}")

        video_flat = video_4.reshape(B * len(self.frame_select), C, H, W)
        video_map = self.video_encoder(video_flat, return_map=True)
        video_map = F.adaptive_avg_pool2d(video_map, (4, 4))
        video_tokens = video_map.reshape(B, len(self.frame_select) * 4 * 4, self.embed_dim)

        audio_map = self.audio_encoder(audio_resized)
        audio_tokens = audio_map.reshape(B, 4 * 4, self.embed_dim)

        if debug_shape:
            print(f"  [DEBUG] video_tokens shape:       {list(video_tokens.shape)}")
            print(f"  [DEBUG] audio_tokens shape:       {list(audio_tokens.shape)}")

        video_tokens, audio_tokens = self._apply_modality_dropout(video_tokens, audio_tokens)

        fused_feat = self.cross_attn(video_tokens, audio_tokens)

        if debug_shape:
            print(f"  [DEBUG] fused_feat shape:         {list(fused_feat.shape)}")

        logits = self.classifier(fused_feat)

        if debug_shape:
            print(f"  [DEBUG] logits shape:             {list(logits.shape)}")

        return logits


# ----------------------------------------------------------------------
# Model Factory
# ----------------------------------------------------------------------

def create_model(
    model_name,
    num_classes=4,
    num_frames=8,
    embed_dim=256,
    num_heads=4,
    dropout=0.3,
    use_modality_dropout=False,
    **kwargs,
):
    """
    创建论文风格模型

    参数:
        model_name:          "audio_only" | "video_only" | "av_cross_attention"
        num_classes:        分类类别数，默认 4
        num_frames:         视频帧数，默认 8
        embed_dim:          特征维度，默认 256
        num_heads:          Cross-Attention 头数，默认 4
        dropout:            分类头 Dropout 概率，默认 0.3
        use_modality_dropout: 是否启用 modality dropout，默认 False

    返回:
        model: nn.Module 实例
    """
    model_name = model_name.lower()

    if model_name == "audio_only":
        model = AudioOnlyNet(num_classes=num_classes, embed_dim=embed_dim)

    elif model_name == "video_only":
        model = VideoOnlyNet(
            num_classes=num_classes,
            num_frames=num_frames,
            embed_dim=embed_dim,
        )

    elif model_name == "av_cross_attention":
        model = AVCrossAttentionNet(
            num_classes=num_classes,
            num_frames=num_frames,
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            use_modality_dropout=use_modality_dropout,
        )

    else:
        raise ValueError(
            f"Unknown model_name: '{model_name}'. "
            f"Supported: 'audio_only', 'video_only', 'av_cross_attention', 'edge_lite'"
        )

    return model


def count_parameters(model):
    """统计模型可训练参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------
# 独立测试
# ----------------------------------------------------------------------

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("论文风格模型前向传播测试")
    print("=" * 60)

    B = 2
    video = torch.randn(B, 8, 3, 224, 224).to(device)
    audio = torch.randn(B, 1, 128, 128).to(device)

    # --- AudioOnlyNet ---
    print("\n[1] AudioOnlyNet")
    model = AudioOnlyNet(num_classes=4, embed_dim=256).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(audio)
    print(f"    audio input:  {list(audio.shape)}")
    print(f"    logits output: {list(logits.shape)}")
    print(f"    params: {count_parameters(model):,}")
    assert list(logits.shape) == [B, 4]

    # --- VideoOnlyNet ---
    print("\n[2] VideoOnlyNet")
    model = VideoOnlyNet(num_classes=4, num_frames=8, embed_dim=256).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(video)
    print(f"    video input:  {list(video.shape)}")
    print(f"    logits output: {list(logits.shape)}")
    print(f"    params: {count_parameters(model):,}")
    assert list(logits.shape) == [B, 4]

    # --- AVCrossAttentionNet ---
    print("\n[3] AVCrossAttentionNet")
    model = AVCrossAttentionNet(
        num_classes=4, num_frames=8, embed_dim=256,
        num_heads=4, dropout=0.3, use_modality_dropout=False
    ).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(video, audio, debug_shape=True)
    print(f"    logits output: {list(logits.shape)}")
    print(f"    params: {count_parameters(model):,}")
    assert list(logits.shape) == [B, 4]

    print("\n" + "=" * 60)
    print("所有模型测试通过!")
    print("=" * 60)


