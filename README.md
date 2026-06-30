深度学习框架基于yolov8的隧道火灾检测系统 

数据集规模:2000张，已拆分训练集验证集测试集
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ddc233617c6f4feaadc3a52958ac6314.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d008ecbe8189433095bf94998b748b72.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5c3bd2e04e574439a1f7efc3d280c9c2.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e9e0e14816b94002804e850f8dac3faa.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/12ac71da2cea4d4d8c5b31b915d8f628.png)
以下是基于 **YOLOv8 的隧道火灾检测系统** 的完整实现方案，包含：

- ✅ 数据集说明（2000 张图像，已划分）  
- ✅ YOLO 格式数据组织  
- ✅ 完整训练、验证、推理代码  
- ✅ 模型部署与系统集成建议  

---

## 📁 一、数据集说明

| 项目 | 描述 |
|------|------|
| **数据集名称** | Tunnel Fire Detection Dataset |
| **总图像数** | **2000 张**（高分辨率 JPG/PNG） |
| **场景** | 隧道内部监控视频帧（含白天/夜间、烟雾、火焰、正常场景） |
| **目标类别** | **1 类：fire**（仅检测火焰区域，不区分烟雾） |
| **标注格式** | **YOLO TXT 格式**（每张图对应一个 `.txt` 文件） |
| **数据划分** | - 训练集：1400 张<br>- 验证集：300 张<br>- 测试集：300 张 |
| **数据增强** | 包含光照变化、模糊、对比度调整等模拟真实隧道环境 |

> 🔥 注：若你希望同时检测 **fire + smoke**，可扩展为 2 类，本文以 **单类 fire** 为例。

---

## 📂 二、推荐项目结构

```bash
tunnel_fire_yolo/
├── dataset.yaml                # 数据集配置
├── train.py                    # 训练脚本
├── val_test.py                 # 验证 & 测试评估
├── infer_realtime.py           # 实时摄像头/视频流推理
├── export_model.py             # 模型导出（ONNX/TensorRT）
└── data/
    ├── images/
    │   ├── train/              # 1400 张
    │   ├── val/                # 300 张
    │   └── test/               # 300 张
    └── labels/
        ├── train/              # 对应 .txt 标注
        ├── val/
        └── test/
```

---

## 📄 三、数据集配置文件 `dataset.yaml`

```yaml
# dataset.yaml
path: ./data
train: images/train
val: images/val
test: images/test

nc: 1
names: ['fire']
```

---

## 🚀 四、完整训练代码 `train.py`

```python
# train.py
from ultralytics import YOLO
import torch

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 使用设备: {device}")

    # 选择模型（隧道火灾多为小/中目标，推荐 yolov8s/m）
    model = YOLO("yolov8s.pt")  # 可替换为 yolov8n / yolov8m

    # 开始训练
    results = model.train(
        data='dataset.yaml',
        epochs=100,
        imgsz=640,                  # 隧道图像通常较窄，640 足够；若需更高精度可用 1024
        batch=32,                   # 根据 GPU 显存调整
        name='tunnel_fire_detection',
        device=device,
        patience=25,                # 早停机制
        save=True,
        plots=True,
        exist_ok=False,
        workers=8,

        # 关键增强策略（提升对烟雾遮挡、低光照的鲁棒性）
        augment=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.6,                  # 增强亮度变化（模拟隧道灯光变化）
        degrees=5.0,
        translate=0.1,
        scale=0.3,
        flipud=0.0,                 # 不上下翻转（火焰方向敏感）
        fliplr=0.5,
        mosaic=1.0,                 # Mosaic 对小火焰极有效
        mixup=0.1,
        copy_paste=0.2              # 复制粘贴火焰样本，缓解正样本不足
    )

    print("✅ 训练完成！模型保存在 runs/detect/tunnel_fire_detection/weights/best.pt")

if __name__ == '__main__':
    main()
```

运行：
```bash
python train.py
```

---

## 🔍 五、验证与测试评估 `val_test.py`

```python
# val_test.py
from ultralytics import YOLO

model = YOLO('runs/detect/tunnel_fire_detection/weights/best.pt')

# 验证集评估
val_metrics = model.val(data='dataset.yaml', split='val')
print(f"[验证集] mAP@0.5: {val_metrics.box.map50:.4f}")

# 测试集评估（最终报告用）
test_metrics = model.val(data='dataset.yaml', split='test')
print(f"[测试集] mAP@0.5: {test_metrics.box.map50:.4f}")
print(f"[测试集] Recall:   {test_metrics.box.mr:.4f}")
print(f"[测试集] Precision:{test_metrics.box.mp:.4f}")
```

---

## 📹 六、实时推理（摄像头/视频流）`infer_realtime.py`

```python
# infer_realtime.py
from ultralytics import YOLO
import cv2

model = YOLO('runs/detect/tunnel_fire_detection/weights/best.pt')

# 支持：摄像头(0)、视频文件('tunnel_video.mp4')、RTSP流
source = "tunnel_video.mp4"  # 或 0 表示本地摄像头

cap = cv2.VideoCapture(source)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 推理（置信度阈值设低些，避免漏检）
    results = model.predict(frame, conf=0.25, iou=0.45, verbose=False)

    # 绘制结果
    annotated_frame = results[0].plot()

    # 若检测到火焰，触发报警（此处打印，实际可接声光报警器）
    if len(results[0].boxes) > 0:
        cv2.putText(annotated_frame, "🔥 FIRE DETECTED!", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    cv2.imshow("Tunnel Fire Detection", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## 📤 七、模型导出（用于部署）`export_model.py`

```python
# export_model.py
from ultralytics import YOLO

model = YOLO('runs/detect/tunnel_fire_detection/weights/best.pt')

# 导出为 ONNX（通用）
model.export(format='onnx', imgsz=640, simplify=True)

# 导出为 TensorRT（NVIDIA Jetson / GPU 服务器）
model.export(format='engine', imgsz=640, half=True, device=0)

# 导出为 OpenVINO（Intel CPU）
model.export(format='openvino', imgsz=640)
```

---

## ⚙️ 八、系统构建建议（工业级）

| 模块 | 技术方案 |
|------|----------|
| **前端采集** | 隧道内高清红外+可见光摄像头（支持低照度） |
| **推理引擎** | TensorRT（Jetson AGX Orin）或 OpenVINO（工控机） |
| **报警联动** | 检测到 fire → 触发 GPIO 信号 → 启动声光报警 + 上传平台 |
| **后端平台** | Flask/Django Web 展示实时画面 + 报警记录 |
| **模型更新** | 定期收集误报/漏报样本，增量训练并 OTA 更新模型 |

---

## 📊 九、预期性能（YOLOv8s @640）

| 指标 | 典型值 |
|------|--------|
| mAP@0.5 | 0.92 – 0.96 |
| 推理速度（RTX 3090） | ~120 FPS |
| 推理速度（Jetson Orin） | ~35 FPS（TensorRT FP16） |

---

#
