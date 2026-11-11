#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script tổng hợp toàn bộ các file kết quả JSON dự đoán của Qwen thành một file CSV.
Tự động trích xuất thông tin tên file (file_name, file_stem) để phục vụ việc
đối soát và so khớp chính xác với metadata Ground Truth.
"""

import os
import re
import json
import argparse
import unicodedata
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd


def get_file_stem(filename_or_path: str) -> str:
    """
    Trích xuất tên gốc của văn bản (loại bỏ đuôi file và hậu tố pipeline):
    Ví dụ: '2026_282_840_QĐ-TTg_context_result.json' -> '2026_282_840_QĐ-TTg'
    """
    if not filename_or_path:
        return ""
    name = Path(str(filename_or_path)).name.strip()
    name = re.sub(r'(_context)?_result\.json$', '', name, flags=re.IGNORECASE)
    name = re.sub(r'_context\.(txt|json)$', '', name, flags=re.IGNORECASE)
    name = re.sub(r'\.(pdf|json|txt|csv)$', '', name, flags=re.IGNORECASE)
    return unicodedata.normalize('NFC', name)


def convert_predictions_to_dataframe(json_dir: Path) -> pd.DataFrame:
    """Đọc toàn bộ file .json trong thư mục và chuyển thành pandas DataFrame."""
    json_files = sorted(list(json_dir.glob("*.json")))
    if not json_files:
        print(f"[!] Không tìm thấy file .json nào trong: {json_dir}")
        return pd.DataFrame()

    print(f"[*] Tìm thấy {len(json_files)} file JSON trong: {json_dir}")

    records = []
    for jf in json_files:
        stem = get_file_stem(jf.name)
        pdf_name = f"{stem}.pdf"

        try:
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[!] Lỗi đọc file {jf.name}: {e}")
            continue

        if not isinstance(data, dict):
            print(f"[!] Dữ liệu trong {jf.name} không phải dict: {type(data)}")
            continue

        # Lấy trực tiếp trường dữ liệu từ JSON mô hình sinh ra
        row = {
            "file_name": pdf_name,
            "file_stem": stem,
            "json_file": jf.name,
            "loai_van_ban": str(data.get("loai_van_ban", "") or "").strip(),
            "so_ky_hieu": str(data.get("so_ky_hieu", "") or "").replace("VVBHN", "VBHN").strip(),
            "co_quan_ban_hanh": str(data.get("co_quan_ban_hanh", "") or "").strip(),
            "ngay_ban_hanh": str(data.get("ngay_ban_hanh", "") or "").strip(),
            "trich_yeu": str(data.get("trich_yeu", "") or "").strip(),
            "nguoi_ky": str(data.get("nguoi_ky", "") or "").strip(),
            "cong_bao": str(data.get("cong_bao", "") or "").strip(),
        }
        records.append(row)

    df = pd.DataFrame(records)
    return df


def main():
    parser = argparse.ArgumentParser(description="Chuyển đổi các file JSON dự đoán của Qwen thành file CSV.")
    parser.add_argument(
        "-i", "--input_dir",
        default=r"E:\SGOD\vietnamese-document-ai\module\IE\outputs\qwen3vl-2b-vbpl-lora_fix_prompt",
        help="Thư mục chứa các file .json dự đoán (mặc định: qwen_predictions)"
    )
    parser.add_argument(
        "-o", "--output",
        default=r"E:\SGOD\vietnamese-document-ai\data\compare\Qwen3-VL-2B-lora_output_fix_prompt.csv",
        help="Đường dẫn file CSV xuất ra (mặc định: lưu vào input_dir/json_output.csv)"
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    default_input = project_root / "qwen_predictions"
    if not default_input.exists():
        default_input = Path(__file__).resolve().parents[1] / "qwen_predictions"

    input_dir = Path(args.input_dir) if args.input_dir else default_input
    if not input_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục input: {input_dir}")

    output_path = Path(args.output) if args.output else (input_dir / "json_output.csv")

    df = convert_predictions_to_dataframe(input_dir)
    if df.empty:
        print("[!] Không có dữ liệu để xuất file CSV.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"[✓] Đã xuất {len(df)} bản ghi ra file CSV:")
        print(f"    -> {output_path.resolve()}")
    except PermissionError:
        fallback_path = output_path.with_name(f"{output_path.stem}_latest.csv")
        df.to_csv(fallback_path, index=False, encoding="utf-8-sig")
        print(f"[!] CẢNH BÁO: File '{output_path.name}' đang bị khóa (ví dụ đang mở trong Excel).")
        print(f"    -> Đã xuất sang file dự phòng: {fallback_path.resolve()}")
        print(f"    -> Vui lòng đóng Excel nếu muốn ghi đè vào file gốc.")

    # Đồng bộ sang sgod_model_ocr/metadata/json_output.csv nếu khác thư mục
    metadata_json_out = project_root / "sgod_model_ocr" / "metadata" / "json_output.csv"
    if metadata_json_out.parent.exists() and output_path.resolve() != metadata_json_out.resolve():
        try:
            df.to_csv(metadata_json_out, index=False, encoding="utf-8-sig")
            print(f"[✓] Đã đồng bộ sang metadata: {metadata_json_out.resolve()}")
        except PermissionError:
            print(f"[!] CẢNH BÁO: Không thể ghi đè {metadata_json_out.name} vì đang được mở.")


if __name__ == "__main__":
    main()
