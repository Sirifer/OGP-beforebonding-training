
# HGCal Wire Anomaly Detection (YOLO + PatchCore)

用于 HGCal 模块 after bonding 阶段的金线异常检测。

方法：
- YOLO：检测金线位置
- PatchCore：异常打分

输出：
- 异常图像
- CSV 分数
- 模块 PDF 报告
- 总报告



## 环境配置

推荐 Python 3.8 / 3.9

```bash
conda create -n hgcal_qc python=3.9
conda activate hgcal_qc
````

安装依赖：

```bash
pip install numpy pandas tqdm opencv-python matplotlib
pip install ultralytics
pip install anomalib
pip install openvino
pip install fpdf PyPDF2
```

---

## 使用方法

1. 修改路径：

```python
ROOT_DIR = Path("输入数据路径")
OUT_ROOT = Path("输出路径")

YOLO_MODEL_PATH = Path("yolo模型.pt")
PATCHCORE_MODEL = Path("patchcore模型.onnx 或 openvino模型")
```

2. 运行：

```bash
python predict_pdf.py
```

---

## 流程说明

1. YOLO 检测金线
2. 裁剪 ROI（256×256）
3. PatchCore 计算 anomaly score
4. 标注异常并生成报告

---

## 特殊规则（重要）

如果 YOLO 没有检测到任何金线：

```
anomaly_score = 1.0
```

用于捕捉：

* 金线缺失
* 严重异常

---

## 输出结构

```
OUT_ROOT/
├── module_xxx/
│   ├── patch/
│   ├── yolo_origin/
│   ├── yolo_abnormal/
│   ├── patchcore_scores.csv
│   └── module_report.pdf
└── report.pdf
```
