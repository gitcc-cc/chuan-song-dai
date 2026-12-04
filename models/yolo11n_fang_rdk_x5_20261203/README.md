# YOLO11n 方块模型 — RDK X5

- 来源：`exp_3_只虹蓝/weights/best.pt`
- 类别：`f`，运行端显示名：`方`
- 输入：`1x3x640x640`
- 原始输出：`1x5x8400`，不含 NMS
- ONNX：FP32、Opset 11、固定尺寸、无动态轴、无 Simplify、无 NMS
- BPU：`bayes-e`、NV12、RGB/NCHW、`data_scale=1/255`、O3
- 转换工具：`hb_mapper 1.24.3` / `hbdk 3.49.15`
- 量化输出余弦相似度：`0.999726`

运行端继续使用项目内 `vision/bpu_model.py` 完成坐标解码和 NMS。
