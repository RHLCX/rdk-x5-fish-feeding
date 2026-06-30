from .av_edge_lite_net import (
    DepthwiseSeparableConv,
    VideoBranchEdgeLite,
    AudioBranchEdgeLite,
    AVEdgeLiteNet,
    create_model as _create_edge_lite,
    count_parameters as _count_params,
)

from .av_paper_fusion_net import (
    AudioOnlyNet,
    VideoOnlyNet,
    AVCrossAttentionNet,
    CrossAttentionFusion,
    AudioEncoder,
    VideoFrameEncoder,
    create_model,
    count_parameters,
)


def create_model(
    model_name=None,
    num_classes=4,
    num_frames=8,
    embed_dim=256,
    num_heads=4,
    dropout=0.3,
    use_modality_dropout=False,
    **kwargs,
):
    """
    统一模型工厂函数

    参数:
        model_name:       "audio_only" | "video_only" | "av_cross_attention" | "edge_lite"
        num_classes:      分类类别数，默认 4
        num_frames:       视频帧数，默认 8
        embed_dim:        特征维度，默认 256 (仅对论文风格模型有效)
        num_heads:        Cross-Attention 头数，默认 4 (仅 av_cross_attention)
        dropout:          分类头 Dropout 概率，默认 0.3 (仅 av_cross_attention)
        use_modality_dropout: 是否启用 modality dropout，默认 False (仅 av_cross_attention)

    返回:
        model: nn.Module 实例
    """
    if model_name is None:
        model_name = "edge_lite"

    model_name = model_name.lower()

    if model_name == "edge_lite":
        return _create_edge_lite(
            num_frames=num_frames,
            video_feature_dim=128,
            audio_feature_dim=128,
            fusion_dim=128,
            num_classes=num_classes,
            dropout=dropout,
        )

    return _create_paper_model(
        model_name=model_name,
        num_classes=num_classes,
        num_frames=num_frames,
        embed_dim=embed_dim,
        num_heads=num_heads,
        dropout=dropout,
        use_modality_dropout=use_modality_dropout,
        **kwargs,
    )


def _create_paper_model(
    model_name,
    num_classes=4,
    num_frames=8,
    embed_dim=256,
    num_heads=4,
    dropout=0.3,
    use_modality_dropout=False,
    **kwargs,
):
    """内部函数: 创建论文风格模型"""
    from .av_paper_fusion_net import create_model as paper_create_model
    return paper_create_model(
        model_name=model_name,
        num_classes=num_classes,
        num_frames=num_frames,
        embed_dim=embed_dim,
        num_heads=num_heads,
        dropout=dropout,
        use_modality_dropout=use_modality_dropout,
        **kwargs,
    )


