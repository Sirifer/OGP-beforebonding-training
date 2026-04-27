import os
import cv2
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from fpdf import FPDF
from ultralytics import YOLO
from anomalib.deploy import OpenVINOInferencer
from PyPDF2 import PdfMerger
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
# =========================================================
# 0. 参数配置
# =========================================================
ANOMALY_THRESHOLD = 0.95

# 总目录：里面很多模块子文件夹，每个子文件夹里才是图片
ROOT_DIR = Path("/cms/user/huangsuyun/bfbonding_ABYOLO/data")

# 输出根目录：不改变原始结构，所有产物放这里（按模块名分子目录）
OUT_ROOT = Path("/cms/user/huangsuyun/bfbonding_ABYOLO/data_output_0330_1")

# 总 PDF（合并各模块 PDF）
PDF_OUT = OUT_ROOT / "report.pdf"

YOLO_MODEL_PATH = Path("/cms/user/huangsuyun/bfbonding_ABYOLO/yolo_seg/runs/segment/train2/weights/best.pt")

# ⚠️ 你这里用的是 OpenVINOInferencer：
# 一般应该给 OpenVINO 导出的模型目录（含 model.xml / model.bin）
# 如果你现在只有 onnx，请先确认 anomalib 的 OpenVINOInferencer 是否支持 onnx 输入。
PATCHCORE_MODEL = Path("/cms/user/huangsuyun/bfbonding_ABYOLO/ANOMALIB_bfbonding/exported_model_bf_0330/weights/onnx/model.onnx")

# YOLO 参数
YOLO_CONF = 0.2
YOLO_IOU = 0.5
WIRE_CLASS_ID = 0

# =========================================================
# 你的 cell 映射表（原样保留）
# =========================================================
CELL_PHOTO_MAP = {
    36 : "1", 38 : "2", 40 : "30", 42 : "13", 44 : "24", 46 : "34", 48 : "5", 50 : "25",
    52 : "82", 54 : "22", 56 : "70", 58 : "83", 60 : "98", 62 : "58", 64 : "48", 66 : "141",
    68 : "61", 70 : "60", 72 : "142", 74 : "129", 76 : "130", 78 : "156", 80 : "180", 82 : "171",
    84 : "136", 86 : "94", 88 : "138", 90 : "163", 92 : "190", 94 : "192", 96 : "126", 98 : "176",
    100 : "154", 102 : "177", 104 : "3", 106 : "4", 108 : "7", 110 : "27", 112 : "28", 114 : "51",
    116 : "63", 118 : "74", 120 : "104", 122 : "105", 124 : "91", 126 : "77", 128 : "93", 130 : "64",
    132 : "80", 134 : "111", 136 : "140", 138 : "139", 140 : "168", 142 : "153", 144 : "179", 146 : "189",
    148 : "150", 150 : "149", 152 : "174", 154 : "161", 156 : "172", 158 : "184", 160 : "196", 162 : "186",
    164 : "198", 166 : "169", 168 : "132", 170 : "133", 172 : "120", 174 : "112", 176 : "99", 178 : "116",
    180 : "102", 182 : "86", 184 : "118", 186 : "85", 188 : "71", 190 : "87", 192 : "57", 194 : "41",
    196 : "31", 198 : "corner_9", 200 : "corner_18", 202 : "corner_95", 204 : "corner_197", 206 : "corner_191",
    208 : "corner_81", 210 : "66", 212 : "52", 214 : "67", 216 : "54", 218 : "55", 220 : "47", 222 : "8",
    224 : "124", 226 : "122", 228 : "185", 230 : "81",
}

def parse_cell_from_filename(img_path: Path) -> str:
    """
    你的文件名示例：
    module_after_bonding_front_check-36-1.BMP
    或输出后：
    module_after_bonding_front_check-36-1.jpg

    解析逻辑：取倒数第二段 = 36
    """
    try:
        parts = img_path.stem.split("-")
        num = int(parts[-2])
        return str(CELL_PHOTO_MAP.get(num, "?"))
    except Exception:
        return "?"

# =========================================================
# PDF 工具函数
# =========================================================
def create_pdf():
    pdf = FPDF(unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=10)
    try:
        pdf.add_font("SourceHanSansSC", style="", fname="SourceHanSansSC-Regular.otf", uni=True)
        pdf.add_font("SourceHanSansSC", style="B", fname="SourceHanSansSC-Bold.otf", uni=True)
        pdf.set_font("SourceHanSansSC", "B", 16)
    except Exception:
        pdf.set_font("Arial", "B", 16)
    return pdf

def add_images_to_pdf(pdf, image_paths, title):
    pdf.add_page()
    font_name = "SourceHanSansSC" if "SourceHanSansSC" in pdf.fonts else "Arial"
    pdf.set_font(font_name, "B", 14)
    pdf.cell(0, 10, title, ln=True, align="C")

    margin = 10
    cols = 5
    gap = 2
    width = (210 - 2 * margin - (cols - 1) * gap) / cols
    img_h = width * 0.75
    row_height = img_h + 10
    y = 25

    for idx, img_path in enumerate(image_paths):
        x = margin + (idx % cols) * (width + gap)
        if idx % cols == 0 and idx != 0:
            y += row_height
            if y > 260:
                pdf.add_page()
                y = 25

        pdf.image(str(img_path), x=x, y=y, w=width, h=img_h)

        cell = parse_cell_from_filename(Path(img_path))
        pdf.set_font(font_name, "", 8)
        pdf.text(x + 2, y + img_h + 5, f"cell {cell}")

# =========================================================
# 单个模块处理函数：输入模块目录，输出模块 PDF 路径或 None
# =========================================================
def process_module(module_dir: Path, yolo, patchcore, out_root: Path):
    module_out = out_root / module_dir.name
    TMP_PATCH_DIR = module_out / "patch"
    YOLO_TMP_DIR = module_out / "yolo_origin"
    ABNORMAL_DIR = module_out / "yolo_abnormal"
    MODULE_PDF = module_out / f"{module_dir.name}_wire_anomaly_report.pdf"

    for d in [TMP_PATCH_DIR, YOLO_TMP_DIR, ABNORMAL_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    img_paths = sorted(
        list(module_dir.glob("*.jpg")) +
        list(module_dir.glob("*.png")) +
        list(module_dir.glob("*.bmp")) +
        list(module_dir.glob("*.BMP"))
    )
    if not img_paths:
        print(f"⚠️ Skip empty folder: {module_dir}")
        return None

    # -------------------------
    # Stage 1: YOLO + crop patch
    # -------------------------
    patch_records = []

    no_yolo_images = []  # 新增：记录YOLO完全没检测到的图
    for img_path in tqdm(img_paths, desc=f"YOLO {module_dir.name}", leave=False):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        results = yolo.predict(
            source=img,
            conf=YOLO_CONF,
            iou=YOLO_IOU,
            verbose=False,
            device="cpu"
        )
        result = results[0]

        # 保存 YOLO 可视化：强制 jpg，避免 BMP 不兼容
        if result.boxes is not None and len(result.boxes) > 0:
            yolo_vis = result.plot()
            cv2.imwrite(str(YOLO_TMP_DIR / f"{img_path.stem}.jpg"), yolo_vis)

        if result.boxes is None or len(result.boxes) == 0:
            # 🔥 YOLO完全没检测到 → 直接当异常
            no_yolo_images.append(img_path.name)
            continue

        H, W = img.shape[:2]

        for idx, box in enumerate(result.boxes):
            cls_id = int(box.cls[0])
            if cls_id != WIRE_CLASS_ID:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

            # bbox 尺寸
            w = x2 - x1
            h = y2 - y1

            # 中心点
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # 正方形边长
            side = max(w, h)

            # 新正方形框
            nx1 = cx - side // 2
            ny1 = cy - side // 2
            nx2 = nx1 + side
            ny2 = ny1 + side

            # 如果越界 → 使用原 bbox
            if nx1 < 0 or ny1 < 0 or nx2 > W or ny2 > H:
                patch = img[y1:y2, x1:x2]
                nx1, ny1, nx2, ny2 = x1, y1, x2, y2
            else:
                patch = img[ny1:ny2, nx1:nx2]

            if patch.size == 0:
                continue
            patch = cv2.resize(patch, (256, 256))
            patch_name = f"{img_path.stem}_wire{idx}.jpg"
            patch_path = TMP_PATCH_DIR / patch_name
            cv2.imwrite(str(patch_path), patch)

            patch_records.append({
                "patch_name": patch_name,
                "source_image": img_path.name,
                "x1": nx1, "y1": ny1, "x2": nx2, "y2": ny2
            })

    patch_df = pd.DataFrame(patch_records)
    if patch_df.empty:
        print(f"✅ No wire patches found in {module_dir.name}")
        return None

    # 为了加速：patch_name -> bbox 信息
    patch_info = patch_df.set_index("patch_name").to_dict(orient="index")

    # -------------------------
    # Stage 2: PatchCore scoring
    # -------------------------
    score_records = {}
    abnormal_images = {}

    for patch_path in tqdm(sorted(TMP_PATCH_DIR.glob("*.jpg")), desc=f"PatchCore {module_dir.name}", leave=False):
        preds = patchcore.predict(str(patch_path))
        if preds is None:
            continue

        patch_name = patch_path.name

        for batch in preds:
            batch = batch if isinstance(batch, (list, tuple)) else [batch]
            for pred in batch:
                score = float(pred.pred_score)
                label = int(pred.pred_label)

                score_records[patch_name] = {"score": score, "label": label}

                if score <= ANOMALY_THRESHOLD:
                    continue

                if patch_name not in patch_info:
                    continue
                row = patch_info[patch_name]

                src_img_name = row["source_image"]
                src_img_path = module_dir / src_img_name

                if src_img_name not in abnormal_images:
                    img = cv2.imread(str(src_img_path))
                    if img is None:
                        continue
                    abnormal_images[src_img_name] = img

                img = abnormal_images[src_img_name]
                x1, y1, x2, y2 = map(int, [row["x1"], row["y1"], row["x2"], row["y2"]])

                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(
                    img, f"{score:.2f}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 255), 2
                )
# -------------------------
# YOLO漏检 → 强制异常（score=1）
    # -------------------------
    for img_name in no_yolo_images:
        src_img_path = module_dir / img_name
        img = cv2.imread(str(src_img_path))
        if img is None:
            continue

        # 整张图标红框（可选）
        H, W = img.shape[:2]
        cv2.rectangle(img, (5, 5), (W - 5, H - 5), (0, 0, 255), 3)

        cv2.putText(
            img, "NO WIRE DETECTED (score=1.00)",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 0, 255), 2
        )

        abnormal_images[img_name] = img

        # 同时写入score_records（方便CSV）
        score_records[f"{img_name}_no_yolo"] = {
            "score": 1.0,
            "label": 1
        }
    # -------------------------
    # 保存 abnormal 整图 (jpg)
    # -------------------------
    for name, img in abnormal_images.items():
        out_path = ABNORMAL_DIR / f"{Path(name).stem}.jpg"
        cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    # -------------------------
    # 保存 PatchCore CSV
    # -------------------------
    rows = []
    for patch_name, v in score_records.items():
        rows.append({
            "patch": patch_name,
            "source_image": patch_name.split("_wire")[0] if "_wire" in patch_name else patch_name,            "score": v["score"],
            "label": v["label"],
            "abnormal": int(v["score"] > ANOMALY_THRESHOLD)
        })
    df = pd.DataFrame(rows)
    df.to_csv(TMP_PATCH_DIR / "patchcore_scores.csv", index=False)

    # -------------------------
    # 生成模块 PDF（只放异常整图）
    # -------------------------
    abnormal_imgs = sorted(
        list(ABNORMAL_DIR.glob("*.jpg")) +
        list(ABNORMAL_DIR.glob("*.jpeg")) +
        list(ABNORMAL_DIR.glob("*.png"))
    )

    if not abnormal_imgs:
        print(f"✅ No abnormal images in {module_dir.name}")
        return None

    pdf = create_pdf()
    add_images_to_pdf(pdf, abnormal_imgs, title=f"Wire Anomaly Report - {module_dir.name}")
    MODULE_PDF.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(MODULE_PDF))

    print(f"✅ Module PDF generated: {MODULE_PDF}")
    return MODULE_PDF

# =========================================================
# 主程序：遍历 ROOT_DIR 下所有模块文件夹
# =========================================================
def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("Loading YOLO...")
    yolo = YOLO(str(YOLO_MODEL_PATH))

    print("Loading PatchCore (OpenVINOInferencer)...")
    patchcore = OpenVINOInferencer(
        path=str(PATCHCORE_MODEL),
        device="CPU"
    )

    module_pdfs = []

    module_dirs = [p for p in sorted(ROOT_DIR.iterdir()) if p.is_dir()]
    if not module_dirs:
        print(f"⚠️ No module folders found under: {ROOT_DIR}")
        return

    print(f"Found {len(module_dirs)} module folders under ROOT_DIR.")

    for module_dir in module_dirs:
        print(f"\n🔍 Processing module: {module_dir.name}")
        pdf_path = process_module(module_dir, yolo, patchcore, OUT_ROOT)
        if pdf_path is not None:
            module_pdfs.append(pdf_path)

    print(f"\nDone. Module PDFs generated: {len(module_pdfs)}")

    # 合并总 PDF（可选）
    if module_pdfs:
        merger = PdfMerger()
        for p in module_pdfs:
            merger.append(str(p))
        merger.write(str(PDF_OUT))
        merger.close()
        print(f"✅ Final merged PDF: {PDF_OUT}")
    else:
        print("⚠️ No module PDFs to merge (no abnormal found).")

if __name__ == "__main__":
    main()

