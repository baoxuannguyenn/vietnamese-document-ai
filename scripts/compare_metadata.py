#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script đối soát và đánh giá kết quả trích xuất của Qwen với Ground Truth (metadata.csv).
Hỗ trợ:
- Tự động chuyển đổi / nạp dữ liệu từ thư mục qwen_predictions (*.json) hoặc file json_output.csv.
- So khớp chính xác 1-1 dựa trên TÊN FILE (file_name / file_stem).
- Fallback so khớp theo số ký hiệu (pure_code) nếu không có tên file.
- Đánh giá chi tiết độ chính xác từng trường (Số ký hiệu, Loại VB, Cơ quan, Ngày ban hành, Người ký).
- Xuất báo cáo chi tiết ra file CSV (UTF-8 BOM hỗ trợ Excel).
"""

import os
import re
import json
import argparse
import unicodedata
from pathlib import Path
from typing import Optional, Tuple
import pandas as pd




def normalize_str(val) -> str:
    """Chuẩn hóa chuỗi văn bản để so khớp không phân biệt hoa thường và khoảng trắng."""
    if pd.isna(val) or val is None:
        return ""
    text = str(val).strip().lower()
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'[\s_]+', ' ', text)
    return text


def extract_pure_code(val) -> str:
    """Trích xuất mã số ký hiệu chuẩn hóa để so sánh."""
    if pd.isna(val) or val is None:
        return ""
    text = str(val).strip().upper()
    text = unicodedata.normalize('NFC', text)
    text = text.replace("VVBHN", "VBHN")
    text = re.sub(r'\s+', '', text)
    # Bắt mã số ký hiệu có dấu gạch chéo (/), hỗ trợ cả ký tự tiếng Việt (như NĐ-CP, QĐ-TTg, TT-BGDĐT)
    match = re.search(r'(\d+[\w\.\-]*/[^\s/]+(?:/[^\s/]+)?)', text)
    if match:
        return match.group(1).strip()
    return text


def normalize_date(val: str) -> str:
    """Chuẩn hóa ngày tháng về dạng DD/MM/YYYY để so khớp công bằng."""
    if not val or pd.isna(val):
        return ""
    s = str(val).strip()
    # DD-MM-YYYY -> DD/MM/YYYY
    s = re.sub(r'^(\d{1,2})-(\d{1,2})-(\d{4})$', r'\1/\2/\3', s)
    # YYYY-MM-DD -> DD/MM/YYYY
    s = re.sub(r'^(\d{4})-(\d{1,2})-(\d{1,2})$', r'\3/\2/\1', s)
    # Chuẩn hóa về 2 chữ số ngày và tháng (VD: 1/5/2026 -> 01/05/2026)
    m = re.match(r'^(\d{1,2})/(\d{1,2})/(\d{4})$', s)
    if m:
        d, mth, y = m.groups()
        s = f"{int(d):02d}/{int(mth):02d}/{y}"
    return s


def exact_match(pred: str, gt: str) -> bool:
    """So khớp chính xác sau khi chuẩn hóa chữ thường và khoảng trắng."""
    p = normalize_str(pred)
    g = normalize_str(gt)
    if not p or not g:
        return False
    return p == g


def match_signer(pred: str, gt: str) -> bool:
    """
    So khớp người ký: Cho phép Qwen trích xuất kèm chức vụ / quân hàm
    (ví dụ: 'Đại tướng Lương Tam Quang' khớp với 'Lương Tam Quang').
    Nghiêm cấm và loại bỏ nếu chuỗi bị dính quốc hiệu, tiêu ngữ, hoặc cơ quan ban hành.
    """
    p = normalize_str(pred)
    g = normalize_str(gt)
    if not p or not g:
        return False
    if p == g:
        return True
    
    # Loại trừ ngay nếu dính quốc hiệu, tiêu ngữ hoặc rác
    junk_patterns = ["cộng hòa", "xã hội", "chủ nghĩa", "việt nam", "độc lập", "tự do", "hạnh phúc"]
    if any(junk in p for junk in junk_patterns):
        return False

    # Tên Ground Truth phải nằm trọn vẹn trong dự đoán
    if g in p:
        # Phần dư (quân hàm, chức danh phía trước như 'đại tướng', 'bộ trưởng',...) không được quá 25 ký tự
        extra_len = len(p) - len(g)
        return extra_len <= 25

    return False


def get_file_stem(filename_or_path: str) -> str:
    """
    Trích xuất tên gốc của văn bản để so khớp:
    Loại bỏ đuôi .pdf, .json, .txt và các hậu tố pipeline như _context_result, _context.
    Ví dụ:
      '2026_282_840_QĐ-TTg_context_result.json' -> '2026_282_840_QĐ-TTg'
      'pdfs/2026_282_840_QĐ-TTg.pdf'            -> '2026_282_840_QĐ-TTg'
    """
    if pd.isna(filename_or_path) or not filename_or_path:
        return ""
    name = Path(str(filename_or_path)).name.strip()
    name = re.sub(r'(_context)?_result\.json$', '', name, flags=re.IGNORECASE)
    name = re.sub(r'_context\.(txt|json)$', '', name, flags=re.IGNORECASE)
    name = re.sub(r'\.(pdf|json|txt|csv)$', '', name, flags=re.IGNORECASE)
    return unicodedata.normalize('NFC', name)


def load_predictions(pred_path: Path) -> pd.DataFrame:
    """
    Tải dữ liệu dự đoán:
    - Nếu là thư mục: đọc tất cả file .json bên trong.
    - Nếu là file .csv: đọc file CSV (nếu thiếu cột tên file thì cố gắng tìm thư mục json đi kèm).
    """
    # Tìm thư mục chứa text context nếu có
    candidate_dirs = [
        Path(__file__).resolve().parents[1] / "dataset_for_qwen",
        Path(__file__).resolve().parents[2] / "dataset_for_qwen",
        Path(__file__).resolve().parents[2] / "sgod_model_ocr" / "dataset_for_qwen",
    ]
    context_dir = None
    for cd in candidate_dirs:
        if cd.exists():
            context_dir = cd
            break

    if pred_path.is_dir():
        json_files = sorted(list(pred_path.glob("*.json")))
        if not json_files:
            raise FileNotFoundError(f"Không tìm thấy file .json nào trong thư mục: {pred_path}")
        print(f"[*] Đang đọc {len(json_files)} file JSON từ: {pred_path.resolve()}")
        records = []
        for jf in json_files:
            stem = get_file_stem(jf.name)
            try:
                with open(jf, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                print(f"[!] Lỗi đọc file {jf.name}: {e}")
                continue

            if isinstance(data, dict):
                # Lấy trực tiếp kết quả trích xuất gốc từ Qwen JSON
                # Chỉ sửa nhanh lỗi ký tự OCR VVBHN -> VBHN nếu có
                raw_code = str(data.get("so_ky_hieu", "") or "").replace("VVBHN", "VBHN")
                
                row = {
                    "file_name": f"{stem}.pdf",
                    "file_stem": stem,
                    "json_file": jf.name,
                    "loai_van_ban": str(data.get("loai_van_ban", "") or "").strip(),
                    "so_ky_hieu": raw_code.strip(),
                    "co_quan_ban_hanh": str(data.get("co_quan_ban_hanh", "") or "").strip(),
                    "ngay_ban_hanh": str(data.get("ngay_ban_hanh", "") or "").strip(),
                    "trich_yeu": str(data.get("trich_yeu", "") or "").strip(),
                    "nguoi_ky": str(data.get("nguoi_ky", "") or "").strip(),
                    "cong_bao": str(data.get("cong_bao", "") or "").strip(),
                }
                records.append(row)
        return pd.DataFrame(records)

    elif pred_path.is_file():
        print(f"[*] Đang đọc file CSV dự đoán: {pred_path.resolve()}")
        df = pd.read_csv(pred_path)
        # Áp dụng hậu xử lý cho từng dòng nếu chưa qua hậu xử lý
        cleaned_records = []
        for _, row in df.iterrows():
            d = row.to_dict()
            d["so_ky_hieu"] = str(d.get("so_ky_hieu", "") or "").replace("VVBHN", "VBHN")
            cleaned_records.append(d)
        return pd.DataFrame(cleaned_records)
    else:
        raise FileNotFoundError(f"Đường dẫn dự đoán không tồn tại: {pred_path}")


def main():
    parser = argparse.ArgumentParser(description="Đối soát và so sánh kết quả trích xuất của Qwen với metadata Ground Truth")
    parser.add_argument(
        "-p", "--pred",
        default=r"E:\SGOD\vietnamese-document-ai\data\compare\Qwen3-VL-2B-lora_output_fix_prompt.csv",
        help="Đường dẫn đến file CSV dự đoán hoặc thư mục chứa các file .json (mặc định: auto detect qwen_predictions)"
    )
    parser.add_argument(
        "-m", "--metadata",
        default=r"E:\SGOD\congbao-vietnam-dataset_test\metadata.csv",
        help="Đường dẫn file metadata.csv Ground Truth (mặc định: sgod_model_ocr/metadata/metadata.csv)"
    )
    parser.add_argument(
        "-o", "--output",
        default=r"E:\SGOD\vietnamese-document-ai\data\compare\Qwen3-VL-2B-lora_test_comparison_result_fix_prompt.csv",
        help="Đường dẫn file CSV kết quả đối soát xuất ra (mặc định: sgod_model_ocr/metadata/comparison_result.csv)"
    )
    parser.add_argument(
        "--match-by",
        choices=["file_name", "code"],
        default="file_name",
        help="Phương pháp so khớp: 'file_name' (theo tên file, khuyến nghị) hoặc 'code' (theo số ký hiệu)"
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    script_dir = Path(__file__).resolve().parent
    metadata_dir = script_dir.parent / "metadata"

    # 1. Xác định đường dẫn file metadata Ground Truth
    if args.metadata:
        metadata_path = Path(args.metadata)
    else:
        metadata_path = metadata_dir / "metadata.csv"
        if not metadata_path.exists():
            metadata_path = project_root / "sgod_model_ocr" / "metadata" / "metadata.csv"

    # 2. Xác định nguồn dữ liệu dự đoán Qwen
    if args.pred:
        pred_source = Path(args.pred)
    else:
        # Ưu tiên thư mục qwen_predictions chứa các file json gốc
        qwen_pred_dir = Path(r"E:\SGOD\21_9_2026\qwen_predictions")
        if not qwen_pred_dir.exists():
            qwen_pred_dir = script_dir.parent / "qwen_predictions"

        if qwen_pred_dir.exists() and any(qwen_pred_dir.glob("*.json")):
            pred_source = qwen_pred_dir
        else:
            pred_source = metadata_dir / "json_output.csv"

    output_path = Path(args.output) if args.output else (metadata_dir / "comparison_result.csv")

    if not metadata_path.exists():
        print(f"[!] Không tìm thấy file Ground Truth: {metadata_path}")
        return

    print("=" * 80)
    print(" ĐỐI SOÁT & ĐÁNH GIÁ CHẤT LƯỢNG TRÍCH XUẤT CỦA QWEN VỚI METADATA GROUND TRUTH")
    print("=" * 80)
    print(f"[*] Nguồn dự đoán:   {pred_source}")
    print(f"[*] Ground Truth:    {metadata_path}")
    print(f"[*] Phương pháp khớp: {args.match_by.upper()}")

    df_pred = load_predictions(pred_source)
    df_gt = pd.read_csv(metadata_path)

    print(f"[*] Số bản ghi dự đoán (Qwen):       {len(df_pred)}")
    print(f"[*] Số bản ghi Ground Truth (Metadata): {len(df_gt)}")

    # Chuẩn bị khóa so khớp tên file (file_stem)
    if "file_stem" not in df_pred.columns:
        if "file_name" in df_pred.columns:
            df_pred["file_stem"] = df_pred["file_name"].apply(get_file_stem)
        elif "json_file" in df_pred.columns:
            df_pred["file_stem"] = df_pred["json_file"].apply(get_file_stem)
        else:
            df_pred["file_stem"] = ""

    # Ground truth file_stem
    if "file_stem" not in df_gt.columns:
        if "file_name" in df_gt.columns:
            df_gt["file_stem"] = df_gt["file_name"].apply(get_file_stem)
        elif "pdf_path" in df_gt.columns:
            df_gt["file_stem"] = df_gt["pdf_path"].apply(get_file_stem)
        else:
            df_gt["file_stem"] = ""

    # Bổ sung fallback nếu file_stem trong GT bị trống
    missing_gt_stem = df_gt["file_stem"] == ""
    if missing_gt_stem.any() and "pdf_path" in df_gt.columns:
        df_gt.loc[missing_gt_stem, "file_stem"] = df_gt.loc[missing_gt_stem, "pdf_path"].apply(get_file_stem)

    # Chuẩn bị khóa so khớp số ký hiệu (pure_code)
    df_pred["pure_code"] = df_pred["so_ky_hieu"].apply(extract_pure_code)
    gt_code_col = "Số, ký hiệu" if "Số, ký hiệu" in df_gt.columns else "so_ky_hieu"
    df_gt["pure_code"] = df_gt[gt_code_col].apply(extract_pure_code)

    # Tạo bảng lookup cho Ground Truth
    gt_by_stem = {}
    for _, row in df_gt.iterrows():
        stem = row.get("file_stem", "")
        if stem and stem not in gt_by_stem:
            gt_by_stem[stem] = row

    gt_by_code = {}
    for _, row in df_gt.iterrows():
        code = row.get("pure_code", "")
        if code and code not in gt_by_code:
            gt_by_code[code] = row

    # Cấu hình các trường cần đánh giá
    field_configs = [
        ("so_ky_hieu", gt_code_col, "Số ký hiệu"),
        ("loai_van_ban", "Loại văn bản", "Loại văn bản"),
        ("co_quan_ban_hanh", "Cơ quan ban hành", "Cơ quan ban hành"),
        ("ngay_ban_hanh", "Ngày ban hành", "Ngày ban hành"),
        ("nguoi_ky", "Người ký", "Người ký"),
    ]

    records = []
    matched_file_count = 0

    for idx, row_pred in df_pred.iterrows():
        stem = row_pred.get("file_stem", "")
        code = row_pred.get("pure_code", "")
        raw_code = str(row_pred.get("so_ky_hieu", "") or "")
        raw_title = str(row_pred.get("trich_yeu", "") or "")
        pred_file_name = str(row_pred.get("file_name", "") or (f"{stem}.pdf" if stem else ""))

        gt_row = None
        match_status = "KHÔNG TÌM THẤY TRONG METADATA"

        if args.match_by == "file_name":
            # 1. Ưu tiên khớp theo tên file
            if stem and stem in gt_by_stem:
                gt_row = gt_by_stem[stem]
                match_status = "KHỚP TÊN FILE"
                matched_file_count += 1
            elif code and code in gt_by_code:
                # Fallback qua số ký hiệu nếu không khớp tên file
                gt_row = gt_by_code[code]
                match_status = "KHỚP MÃ SỐ KÝ HIỆU (FALLBACK)"
                matched_file_count += 1
        else:
            # So khớp theo mã
            if code and code in gt_by_code:
                gt_row = gt_by_code[code]
                match_status = "KHỚP MÃ SỐ KÝ HIỆU"
                matched_file_count += 1
            elif stem and stem in gt_by_stem:
                gt_row = gt_by_stem[stem]
                match_status = "KHỚP TÊN FILE (FALLBACK)"
                matched_file_count += 1

        rec = {
            "STT": idx + 1,
            "Trạng thái tìm thấy": match_status,
            "Tên file (Qwen)": pred_file_name,
            "Tên file (Metadata)": str(gt_row.get("file_name", "") or "") if gt_row is not None else "",
            "File stem": stem,
        }

        matched_field_count = 0
        total_eval_fields = len(field_configs)
        mismatch_notes = []

        if gt_row is not None:
            for pred_col, gt_col, display_label in field_configs:
                val_p = str(row_pred.get(pred_col, "") or "")
                val_g = str(gt_row.get(gt_col, "") or "")

                if pred_col == "so_ky_hieu":
                    p_code = extract_pure_code(val_p)
                    g_code = extract_pure_code(val_g)
                    is_ok = (p_code == g_code and p_code != "") or exact_match(val_p, val_g)
                elif pred_col == "ngay_ban_hanh":
                    is_ok = exact_match(normalize_date(val_p), normalize_date(val_g))
                elif pred_col == "co_quan_ban_hanh":
                    # Cơ quan ban hành PHẢI khớp chính xác (sau khi chuẩn hóa khoảng trắng/chữ thường)
                    # Tuyệt đối không chấp nhận các trường hợp bóc dính Quốc hiệu 'CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM'
                    is_ok = exact_match(val_p, val_g)
                elif pred_col == "nguoi_ky":
                    is_ok = match_signer(val_p, val_g)
                else:
                    is_ok = exact_match(val_p, val_g)

                status_str = "ĐÚNG" if is_ok else "SAI"
                if is_ok:
                    matched_field_count += 1
                else:
                    mismatch_notes.append(f"{display_label} (Qwen: '{val_p}' != GT: '{val_g}')")

                rec[f"Khớp {display_label}"] = status_str
                rec[f"{display_label} (Qwen)"] = val_p
                rec[f"{display_label} (Metadata)"] = val_g

            rec["Số trường đúng"] = f"'{matched_field_count}/{total_eval_fields}"
            rec["Tỷ lệ đúng (%)"] = round(matched_field_count / total_eval_fields * 100, 1)

            if matched_field_count == total_eval_fields:
                rec["Ghi chú"] = f"Khớp chính xác hoàn toàn {total_eval_fields}/{total_eval_fields} trường"
            else:
                rec["Ghi chú"] = "Sai lệch: " + "; ".join(mismatch_notes)

            rec["Trích yếu (Qwen)"] = raw_title
            rec["Trích yếu (Metadata)"] = str(gt_row.get("Trích yếu", "") or "")
            rec["Công báo (Qwen)"] = str(row_pred.get("cong_bao", "") or "")
            rec["Công báo (Metadata)"] = str(gt_row.get("Công báo", "") or "")
            rec["PDF Path (Metadata)"] = str(gt_row.get("pdf_path", "") or "")
        else:
            for pred_col, _, display_label in field_configs:
                rec[f"Khớp {display_label}"] = "N/A"
                rec[f"{display_label} (Qwen)"] = str(row_pred.get(pred_col, "") or "")
                rec[f"{display_label} (Metadata)"] = ""

            rec["Số trường đúng"] = "N/A"
            rec["Tỷ lệ đúng (%)"] = "N/A"
            rec["Ghi chú"] = "Không tìm thấy văn bản tương ứng trong metadata Ground Truth"
            rec["Trích yếu (Qwen)"] = raw_title
            rec["Trích yếu (Metadata)"] = ""
            rec["Công báo (Qwen)"] = str(row_pred.get("cong_bao", "") or "")
            rec["Công báo (Metadata)"] = ""
            rec["PDF Path (Metadata)"] = ""

        records.append(rec)

    df_result = pd.DataFrame(records)

    # In kết quả thống kê
    total_samples = len(df_pred)
    print("\n" + "-" * 80)
    print(f"[+] KẾT QUẢ SO KHỚP VĂN BẢN (THEO {args.match_by.upper()}):")
    print(f"    - Tổng số mẫu Qwen dự đoán:                   {total_samples}")
    print(f"    - Số mẫu ghép nối thành công với Metadata:   {matched_file_count} / {total_samples} ({matched_file_count / total_samples * 100:.2f}%)")
    print("-" * 80)

    matched_df = df_result[df_result["Trạng thái tìm thấy"].str.startswith("KHỚP")]
    if len(matched_df) > 0:
        print("\n[+] ĐÁNH GIÁ ĐỘ CHÍNH XÁC CHI TIẾT TỪNG TRƯỜNG DỮ LIỆU TRÊN CÁC VĂN BẢN ĐÃ KHỚP:")
        print(f"{'Trường thông tin':<22} | {'Khớp chính xác':<16} | {'Tỷ lệ chính xác':<16}")
        print("-" * 62)

        for _, _, display_label in field_configs:
            match_col = f"Khớp {display_label}"
            if match_col in matched_df.columns:
                count = (matched_df[match_col] == "ĐÚNG").sum()
                ratio = (count / len(matched_df)) * 100
                print(f"{display_label:<22} | {count:<16} | {ratio:.2f}%")

        # Thống kê số văn bản đúng tuyệt đối 5/5 trường
        perfect_match_count = (matched_df["Số trường đúng"] == f"'{len(field_configs)}/{len(field_configs)}").sum()
        perfect_ratio = (perfect_match_count / len(matched_df)) * 100
        print("-" * 62)
        print(f"{'Khớp hoàn hảo 5/5 trường':<22} | {perfect_match_count:<16} | {perfect_ratio:.2f}%")

    # Xuất file CSV kết quả đối soát
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df_result.to_csv(output_path, index=False, encoding="utf-8-sig")
        print("\n" + "=" * 80)
        print(f"[✓] ĐÃ XUẤT FILE KẾT QUẢ ĐỐI SOÁT THÀNH CÔNG:")
        print(f"    -> Đường dẫn: {output_path.resolve()}")
    except PermissionError:
        fallback_path = output_path.with_name(f"{output_path.stem}_latest.csv")
        df_result.to_csv(fallback_path, index=False, encoding="utf-8-sig")
        print("\n" + "=" * 80)
        print(f"[!] CẢNH BÁO: File '{output_path.name}' đang được mở bởi ứng dụng khác (ví dụ Microsoft Excel).")
        print(f"    -> Đã tự động lưu kết quả vào file dự phòng: {fallback_path.resolve()}")
        print(f"    -> Vui lòng đóng Excel và chạy lại nếu muốn ghi đè vào file gốc.")
        output_path = fallback_path

    print(f"    -> Tổng số dòng: {len(df_result)}")
    print(f"    -> Mẹo: File được mã hóa UTF-8 BOM (utf-8-sig), mở trực tiếp trong Excel")
    print(f"       hiển thị tiếng Việt hoàn hảo và dễ dàng lọc theo cột 'ĐÚNG' / 'SAI'.")
    print("=" * 80)


if __name__ == "__main__":
    main()
