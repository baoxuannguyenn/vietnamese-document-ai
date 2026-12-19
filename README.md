# Vietnamese Document AI

Hệ thống xử lý và trích xuất thông tin tự động (End-to-End Document AI) cho các **văn bản quy phạm pháp luật, văn bản hành chính Việt Nam** từ file PDF scan hoặc hình ảnh thành dữ liệu JSON có cấu trúc.

---

## Tổng quan

Văn bản hành chính và pháp luật Việt Nam (Nghị định, Quyết định, Thông tư, Văn bản hợp nhất...) thường có nhiều trang, dấu thanh tiếng Việt dày đặc, chèn chữ ký số ở lề/đầu trang và khối chữ ký nhiều bên phức tạp.

Dự án giải quyết trọn vẹn luồng xử lý từ tài liệu thô đến dữ liệu JSON chuẩn hóa sẵn sàng lưu cơ sở dữ liệu:

1. **Module 1 — Nhận diện chữ quang học (`module/OCR`)**: Phát hiện vị trí từng dòng văn bản (text-line detection) bằng **YOLOv11m** (đã fine-tune), nhận diện tiếng Việt theo từng dòng bằng **VietOCR (VGG-Transformer)** (đã fine-tune), và khôi phục thứ tự đọc tự nhiên theo tọa độ.
2. **Lọc ngữ cảnh & Định vị khối chữ ký**: Loại bỏ nhiễu chữ ký số, tách phần đầu/trích yếu trang 1 và tự động tìm khối chữ ký/xác thực trên tài liệu nhiều trang để tránh tràn ngữ cảnh.
3. **Module 2 — Trích xuất thông tin (`module/IE`)**: Sử dụng **Qwen3-VL-2B-Instruct** fine-tune bằng **LoRA (PEFT)** để bóc tách chính xác **7 trường metadata** ra định dạng JSON.

---

## Kiến trúc hệ thống

```text
Tài liệu PDF / Ảnh Scan
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ 1. Giai đoạn OCR (module/OCR)                            │
│    PyMuPDF (200 DPI) ─► YOLOv11m Line Detection (1024px) │
│                      ─► VietOCR (VGG-Transformer)        │
│                      ─► Box Sorter (Sắp xếp thứ tự đọc)  │
└──────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ 2. Xử lý ngữ cảnh (Context Builder)                      │
│    Lọc Header trang 1 + Định vị khối chữ ký đa trang     │
└──────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ 3. Giai đoạn Trích xuất Thông tin (module/IE)            │
│    Qwen3-VL-2B-Instruct + LoRA Adapter (r=16, alpha=32)  │
└──────────────────────────────────────────────────────────┘
        │
        ▼
Dữ liệu JSON chuẩn hóa (7 trường thông tin hành chính)
```

---

## 7 Trường thông tin đầu ra

| Trường JSON | Tên gọi | Mô tả | Ví dụ |
| :--- | :--- | :--- | :--- |
| `loai_van_ban` | Loại văn bản | Nghị định, Quyết định, Thông tư, Văn bản hợp nhất... | `"Nghị định"` |
| `so_ky_hieu` | Số, ký hiệu | Mã định danh chính thức của văn bản | `"383/2026/NĐ-CP"` |
| `co_quan_ban_hanh` | Cơ quan ban hành | Tên cơ quan chủ quản ban hành văn bản | `"CHÍNH PHỦ"` |
| `ngay_ban_hanh` | Ngày ban hành | Ngày ký ban hành (`DD/MM/YYYY`) | `"08/10/2026"` |
| `trich_yeu` | Trích yếu | Tóm tắt nội dung chính của văn bản | `"Sửa đổi, bổ sung một số điều..."` |
| `nguoi_ky` | Người ký | Họ tên người có thẩm quyền ký | `"Lê Tiến Châu"` |
| `cong_bao` | Công báo | Số Công báo và ngày đăng tải (nếu có) | `"Công báo số 557 ngày 2026-10-19"` |

---

## Kết quả đánh giá thực nghiệm

### 1. Giai đoạn OCR (Mô hình đã fine-tune)

| Thành phần | Mô hình | Tập Train | Tập Test | Kết quả |
| :--- | :--- | :---: | :---: | :--- |
| **Phát hiện dòng (Text-Line Detection)** | YOLOv11m (fine-tuned) | 6,000 ảnh | 680 ảnh | **0.995 mAP@50**, **0.947 mAP@50-95** |
| **Nhận diện chữ (Text Recognition)** | VietOCR (`vgg_transformer`, fine-tuned) | 223,000 ảnh dòng | 23,000 ảnh dòng | **0.98% CER**, **3.93% WER** |

### 2. Giai đoạn Trích xuất Thông tin (`Qwen3-VL-2B-Instruct`)

Đánh giá trên **100 văn bản test** (`data/compare/`) với **5 trường đối soát chính** (`so_ky_hieu`, `loai_van_ban`, `co_quan_ban_hanh`, `ngay_ban_hanh`, `nguoi_ky`):

| Phiên bản mô hình | Khớp trọn vẹn 5/5 | Độ chính xác TB | Số ký hiệu | Loại văn bản | Cơ quan ban hành | Ngày ban hành | Người ký |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen3-VL-2B-Instruct` | 21.0% | 76.8% | 91.0% | 69.0% | 52.0% | 81.0% | 91.0% |
| **LoRA Fine-tuned (`v2`)** | **88.0%** | **95.6%** | **93.0%** | **99.0%** | **94.0%** | **98.0%** | **94.0%** |

> **Điểm nổi bật:** Chỉ với **80 văn bản gán nhãn** để fine-tune LoRA (`r=16`, `lora_alpha=32` trên các lớp attention và MLP của `Qwen3-VL-2B-Instruct`), tỷ lệ khớp đúng hoàn toàn 5/5 trường tăng **+67.0 điểm %** (21.0% → 88.0%); riêng trường **Cơ quan ban hành** tăng từ 52.0% → 94.0% và **Loại văn bản** từ 69.0% → 99.0%.

---

## Cấu trúc thư mục

```text
vietnamese-document-ai/
├── app/
│   ├── main.py                       # FastAPI server (upload, extract, CRUD MongoDB)
│   └── static/index.html             # Giao diện Web UI tải tài liệu & tra cứu
├── db/
│   └── mongo.py                      # Lớp kết nối & lưu trữ MongoDB (documents, ocr_pages)
├── pipeline/
│   └── document_pipeline.py          # Pipeline tổng hợp End-to-End (OCR + Context + Qwen3-VL)
├── module/
│   ├── OCR/
│   │   ├── config/ocr.yaml           # Cấu hình YOLO, VietOCR, DPI và sắp xếp dòng
│   │   ├── model/                    # WordDetector (YOLO) & TextRecognizer (VietOCR)
│   │   ├── pipeline/ocr_pipeline.py  # Class OCRPipeline xử lý PDF/Ảnh
│   │   ├── script/                   # Script chạy batch OCR & tạo context prompt
│   │   ├── utils/box_utils.py        # Thuật toán sắp xếp bounding box theo thứ tự đọc
│   │   └── weights/                  # Weights YOLO & VietOCR đã fine-tune
│   └── IE/
│       ├── checkpoint/               # LoRA adapter weights & config (PEFT)
│       ├── inference/                # Script inference độc lập cho Qwen3-VL
│       ├── scripts/run_IE.py         # Class QwenFinetuneInference
│       └── outputs/                  # Kết quả JSON dự đoán từ module IE
├── scripts/
│   ├── compare_metadata.py           # Đối soát & chấm điểm từng trường với Ground Truth
│   ├── convert_json_to_csv.py        # Chuyển đổi kết quả JSON sang CSV
│   ├── convert_metadata.py           # Tiện ích chuẩn hóa metadata
│   └── extract_metadata_prompt.py    # Xây dựng prompt & tập dữ liệu ChatML
├── data/
│   ├── compare/                      # Báo cáo CSV đối soát giữa Base và LoRA
│   └── processed/                    # File context và dữ liệu huấn luyện JSONL
└── requirements.txt
```

---

## Cài đặt

```bash
git clone https://github.com/baoxuannguyenn/VietDocAI.git
cd VietDocAI
pip install -r requirements.txt
```

---

## Hướng dẫn sử dụng

### 1. Chạy Pipeline End-to-End (Python)

```python
from pipeline.document_pipeline import DocumentPipeline

pipeline = DocumentPipeline(
    ocr_config_path="module/OCR/config/ocr.yaml",
    lora_path="module/IE/checkpoint",
    yolo_weight="module/OCR/weights/best_yolo_ep100.pt",
    vietocr_weight="module/OCR/weights/vgg_transformer_best.pth",
)

result = pipeline.process(
    input_source="path/to/document.pdf",
    save_result="results/output.json",
)
print(result)
```

### 2. Chạy Batch OCR hàng loạt

```bash
python module/OCR/script/batch_ocr.py \
    --config module/OCR/config/ocr.yaml \
    --input_dir path/to/pdfs \
    --output_dir results/ocr_output \
    --dpi 200
```

### 3. Triển khai Web App & API (FastAPI + MongoDB)

1. Tạo file `.env` từ mẫu `.env.example` và cấu hình `MONGODB_URI` (local hoặc MongoDB Atlas) cùng `LOAD_IN_4BIT=true` (khuyến nghị cho GPU 4GB VRAM, đặt `false` nếu dùng GPU ≥ 8GB VRAM):

```bash
cp .env.example .env
```

2. Khởi chạy FastAPI server:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

* **Giao diện Web UI:** `http://localhost:8000`
* **Swagger API Docs:** `http://localhost:8000/docs`

### 4. Tùy chỉnh cấu hình (`module/OCR/config/ocr.yaml`)

* `dataset.dpi`: Độ phân giải khi render PDF sang ảnh (mặc định `200`)
* `detector.imgsz`: Kích thước ảnh đầu vào cho YOLOv11m (mặc định `1024`)
* `detector.conf_thres` / `iou_thres`: Ngưỡng confidence và IoU NMS (`0.25` / `0.45`)
* `recognizer.config_base`: Kiến trúc VietOCR (`vgg_transformer`)

---

## Công nghệ sử dụng

* **Computer Vision & OCR:** PyTorch, Ultralytics (YOLOv11m), VietOCR (`vgg_transformer`), OpenCV, PyMuPDF (`fitz`)
* **LLM / VLM Fine-tuning:** Hugging Face `transformers`, `peft` (LoRA), `accelerate`, `Qwen/Qwen3-VL-2B-Instruct`
* **Backend & Database:** FastAPI, Uvicorn, PyMongo (MongoDB)
