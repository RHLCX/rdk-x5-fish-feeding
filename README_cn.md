# 基于 RDK X5 的鱼群摄食强度识别与投喂提示系统

这个仓库是嵌入式比赛项目的主要代码。项目用水下视频和水声信号判断鱼群摄食强度，并在 RDK X5 上完成模型部署和推理验证。

## 主要内容

- `models/`：音视频融合模型结构。
- `data/`：训练和推理用的数据读取代码。
- `preprocess_av_dataset.py`：音视频样本预处理。
- `train_paper_fusion.py`：模型训练。
- `inference_paper_fusion.py`：本地推理测试。
- `export_paper_fusion_onnx.py`：导出 ONNX。
- `upper_computer_rdk_demo.py`：上位机演示程序。
- `rdk_x5_conversion/`：RDK X5 转换、板端推理和实时服务代码。
- `水听器/`：水听器 UDP 接收和音频特征生成代码。

## 运行说明

本仓库只放主要代码，不包含数据集、训练权重、ONNX 文件和 RDK `.bin` 模型。实际运行前需要准备数据、模型文件和 RDK X5 网络配置。

上位机演示入口：

```bash
python upper_computer_rdk_demo.py
```

RDK X5 本地实时服务入口：

```bash
python3 rdk_x5_conversion/rdk_local_av_service.py --backend hbdnn --publish-dashboard
```

## 当前完成情况

当前代码已经完成音视频融合模型训练、ONNX 导出、RDK X5 转换验证、上位机联动推理、水听器数据接收和板端实时服务整理。
