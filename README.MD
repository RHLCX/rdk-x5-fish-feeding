# Fish Feeding Intensity Recognition on RDK X5

This repository contains the main code for an embedded competition project. The system uses underwater video and hydrophone audio to estimate fish feeding intensity, then runs the deployed model on an RDK X5 board.

## Files

- `models/`: audio-video fusion model.
- `data/`: dataset loading code.
- `preprocess_av_dataset.py`: audio and video preprocessing.
- `train_paper_fusion.py`: model training.
- `inference_paper_fusion.py`: local inference test.
- `export_paper_fusion_onnx.py`: ONNX export.
- `upper_computer_rdk_demo.py`: Windows upper-computer demo.
- `rdk_x5_conversion/`: RDK X5 conversion, board inference and live service code.
- `水听器/`: hydrophone UDP receiving and audio feature generation.

## Notes

The repository only includes source code. Datasets, checkpoints, ONNX files and RDK `.bin` models are not included.

Upper-computer demo:

```bash
python upper_computer_rdk_demo.py
```

RDK X5 live service:

```bash
python3 rdk_x5_conversion/rdk_local_av_service.py --backend hbdnn --publish-dashboard
```
