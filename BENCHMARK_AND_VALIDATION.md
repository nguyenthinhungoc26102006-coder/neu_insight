# Kiểm chứng thực thi (môi trường kiểm thử)

Đã kiểm thử pipeline Python trên bộ dữ liệu BTC được cung cấp **trong môi trường làm việc riêng**, không sao chép điểm BTC vào gói mã nguồn này. Các con số đo thực tế phụ thuộc CPU/RAM và có thể thay đổi giữa các lần chạy.

## Kiểm tra chức năng

- Chạy `python -m pytest tests -q`: **17 kiểm thử đạt** (sau Phase 1b của SPEC_XAI; pytest ghi vào thư mục tạm).
- Kiểm thử REST API: POST upload cả bảng điểm và thời khóa biểu, xem `/api/summary`, `/api/anomalies`, `/api/sections/{id}`, `/api/students/{id}`, tải `/api/download/*`: tất cả trả HTTP 200 khi hoàn tất.
- Bộ giả lập: nhận diện lớp được tiêm lệch cao (`HIGH_INFLATION`), lệch thấp (`UNUSUALLY_STEEP`), và nén phân phối (`SUSPICIOUS_DISTRIBUTION`). Lớp nén phân phối không bị tự động dịch điểm.
- Trường hợp L0186 của dữ liệu BTC có thiếu điểm quá trình: `DATA_QUALITY_REVIEW`, không tự động hiệu chỉnh.

## Kiểm tra hiệu năng

- Dữ liệu BTC thực: 38.342 bản ghi, 877 lớp, thời gian pipeline khoảng **11–12 giây**.
- Dữ liệu **giả lập** tăng quy mô bằng 18 bản sao độc lập có mã lớp/sinh viên riêng (để tránh đếm trùng), có nhiễu nhỏ: **103.680 bản ghi, 3.456 lớp, 4.320 mã sinh viên**; pipeline chạy trong **18,15 giây** ở môi trường kiểm thử. Thời gian đo bao gồm làm sạch, tạo đặc trưng, huấn luyện theo năm, phát hiện, hiệu chỉnh và TCI; không bao gồm thời gian upload tệp qua mạng.
- Test này chỉ cho thấy hệ thống xử lý được trên 100.000 bản ghi mô phỏng, **chưa chứng minh** hiệu suất production hoặc tính đúng đắn trên dữ liệu ngoài phân phối đã kiểm thử.

## Hạn chế phải trình bày với BTC

- Chưa có nhãn lạm phát điểm/điều chỉnh được giảng viên thẩm định, nên không công bố Precision/F1 trên dữ liệu thật.
- Z và q-value dùng xấp xỉ cần hiệu chỉnh giả thuyết; chưa được chứng minh là phép kiểm định chính xác cho mọi nhóm môn.
- Trọng số Anomaly Score, giới hạn dịch 1,5, bảng quy đổi GPA 4 và ngưỡng PROVISIONAL là **cấu hình nghiên cứu**, không phải quy chế chính thức.
- TCI chỉ tính trên điểm thuộc các học phần quan sát, không đại diện GPA toàn trường.
- Mặc định ứng dụng chỉ phục vụ demo cục bộ, không có phân quyền/rà soát con người để triển khai học vụ thật.

## Phase 0 – Sinh viên chưa có lịch sử điểm (SPEC_XAI, đo ngày 19/12/2026)

Thay đổi: Ridge điền trung vị + cột chỉ báo thiếu (thay cho điền 0); thêm đặc trưng `is_new_student`, `is_censored_history`
cho Ridge và CatBoost; lớp có `censored_fraction > 0,5` chỉ được REVIEW_REQUIRED; bán kính conformal theo (nhóm môn × có lịch sử).
"Trước" = mã ở commit `11ade88`. Trạng thái lịch sử của bản "trước" được gán bằng cùng quy tắc, chỉ để nhóm kết quả.

**Kiểm chứng quy tắc năm vào trường = 1958 + số khóa:** dữ liệu BTC khớp ở cả 7 khóa kiểm tra được (K61→2019 … K67→2025).
Dữ liệu demo **không khớp** (K61–K65 xuất hiện sớm nhất muộn hơn 1 năm), vì `make_demo.py` gán khóa theo năm của dòng
chứ không theo SV; hệ thống ghi lệch này vào `summary.history.cohort_entry_check` và cảnh báo, không tự sửa.
Demo vì vậy không có NEW_STUDENT.

### Tỷ lệ dòng `prior_count == 0` theo năm (dữ liệu BTC)

| Năm | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|
| Số dòng | 2.202 | 831 | 803 | 753 | 910 | 1.121 | 1.194 |
| Tỷ lệ | 56,6% | 16,1% | 15,0% | 14,0% | 16,9% | 18,7% | 16,6% |

Theo trạng thái (toàn bộ 38.342 dòng): HAS_HISTORY 30.528; NEW_STUDENT 4.190; CENSORED_HISTORY 3.624;
6.579 dòng thuộc khóa vào trường trước 2019 (`history_truncated`); 42 dòng không đọc được khóa.

### MAE theo năm (trước → sau)

| Năm | Demo – Ridge | Demo – mô hình chọn | BTC – Ridge | BTC – mô hình chọn |
|---|---|---|---|---|
| 2020 | 1,429 → 1,158 | 1,429 → 1,158 (Ridge) | 1,707 → 1,611 | 1,707 → 1,611 (Ridge) |
| 2021 | 1,013 → 0,829 | 0,821 → 0,831 | 1,500 → 1,385 | 1,277 → 1,239 |
| 2022 | 1,055 → 0,839 | 0,834 → 0,840 | 1,451 → 1,287 | 1,253 → 1,235 |
| 2023 | 1,011 → 0,839 | 0,840 → 0,843 | 1,668 → 1,400 | 1,218 → 1,162 |
| 2024 | 1,009 → 0,878 | 0,873 → 0,874 | 1,409 → 1,169 | 1,007 → 0,994 |
| 2025 | – | – | 1,337 → 1,116 | 0,969 → 0,966 |

Ridge giảm MAE ở mọi năm trên cả hai bộ dữ liệu. Trên demo, CatBoost (mô hình được chọn từ 2021) tăng 0,001–0,010 do có thêm
hai đặc trưng; trên dữ liệu BTC mô hình được chọn giảm MAE ở mọi năm.

### MAE và bias (điểm thực − kỳ vọng) theo trạng thái lịch sử, mô hình được chọn

| Bộ dữ liệu | Trạng thái | n | MAE trước → sau | Bias trước → sau |
|---|---|---|---|---|
| Demo | HAS_HISTORY | 4.788 | 0,960 → 0,910 | +0,185 → +0,166 |
| Demo | CENSORED_HISTORY | 12 | 0,772 → 0,684 | +0,438 → +0,349 |
| BTC | HAS_HISTORY | 27.912 | 1,178 → 1,149 | −0,065 → −0,065 |
| BTC | NEW_STUDENT | 3.685 | 1,470 → 1,368 | +0,971 → +0,849 |
| BTC | CENSORED_HISTORY | 1.877 | 1,342 → 1,353 | −0,079 → −0,035 |
| BTC | Không lịch sử (gộp) | 5.562 | 1,427 → 1,363 | +0,617 → +0,551 |

|bias| của nhóm không có lịch sử giảm trên cả hai bộ. Tân SV vẫn được dự báo thấp hơn thực tế khoảng 0,85 điểm:
mô hình chưa có thông tin đầu vào nào về năng lực của SV năm nhất.

### Tác động lên phát hiện và hiệu chỉnh (dữ liệu BTC)

- Mô hình thay đổi nên phần dư thay đổi: 30/877 lớp đổi nhãn, 28 lớp đổi trạng thái hiệu chỉnh;
  số lớp ADJUSTMENT_PROPOSED từ 11 thành 16.
- 1 lớp (L0090, HIGH_INFLATION, 100% SV thiếu lịch sử) bị chặn từ ADJUSTMENT_PROPOSED xuống REVIEW_REQUIRED.
  Không lớp nào có `censored_fraction > 0,5` được ADJUSTMENT_PROPOSED.
- Bán kính conformal 95%: có lịch sử 3,22; không lịch sử 3,41; toàn cục 3,25.
- Demo: 5 lớp tiêm lệch vẫn nhận đúng nhãn và trạng thái như trước.

## Phase 1 – SHAP cho điểm kỳ vọng (`app/explain.py`, đo ngày 19/12/2026)

Mỗi năm dự báo, mô hình đã chọn được dựng lại với cùng dữ liệu huấn luyện và tham số như `modeling.py`, rồi tính SHAP
(Ridge: SHAP tuyến tính chính xác; CatBoost: TreeSHAP của CatBoost) và cộng theo 5 nhóm `ability`, `experience`,
`course`, `cohort`, `time`.

| Kiểm tra | Demo | Dữ liệu BTC |
|---|---|---|
| Dự báo của mô hình dựng lại so với `expected` (sai số lớn nhất) | 0 ở cả 5 năm | 0 ở cả 6 năm |
| \|`shap_baseline` + tổng `shap_*` − `expected`\| lớn nhất | 9·10⁻¹⁶ | 9·10⁻¹⁶ |
| `shap_baseline` trong một năm (bỏ dòng bị cắt ở 0/10) | hằng số, độ lệch chuẩn 0 | hằng số, độ lệch chuẩn 0 |
| Tương quan `shap_ability` với điểm TB trước đó | 0,98 | 0,93 |
| Thời gian chạy `explain_predictions` | 27 giây | 44 giây |

Gần như toàn bộ thời gian là để huấn luyện lại CatBoost; phần tính SHAP chỉ mất khoảng 0,1 giây mỗi năm.

## Phase 1b – Cơ cấu trọng số theo lớp (đo ngày 19/12/2026)

Trọng số chỉ lấy từ cột `Cơ cấu trọng số suy ra (CC/KTTX/Thi, %)`. Lớp để trống được điền theo thứ tự: cùng môn,
cùng năm học, cùng kỳ, đúng 1 cơ cấu khai báo và khớp điểm (COURSE_TERM_FILLED) → lớp một đầu điểm (SINGLE_SCORE)
→ cơ cấu đã khai báo trong cùng năm học khớp điểm (VERIFIED_MATCH, ≤ 5% dòng lệch > 0,15) → MISSING.

**Số lớp theo nguồn trọng số (dữ liệu BTC, 877 lớp):** DECLARED 522 · COURSE_TERM_FILLED 7 · SINGLE_SCORE 168
(114 lớp chỉ Thi, 54 lớp chỉ CC; gồm cả 90 lớp đồ án để trống) · VERIFIED_MATCH 129 · MISSING 51.
Không lớp nào có hai cơ cấu. Với `weight_inference = "declared_only"`: DECLARED 522, COURSE_TERM_FILLED 7, MISSING 348.

**Nhóm tham chiếu:** ở mọi lớp có cơ cấu mà không bị `peer_scheme_mixed`, 100% lớp tham chiếu cùng cơ cấu.
11 lớp phải so với nhóm tham chiếu khác cơ cấu (`peer_scheme_mixed`). 38 lớp bị DATA_QUALITY_REVIEW vì thiếu cơ cấu.
Không lớp đồ án hoặc lớp thiếu cơ cấu nào được ADJUSTMENT_PROPOSED.

### Thử nghiệm âm: thêm `w_attendance`, `w_continuous`, `w_exam` vào đặc trưng mô hình (đã bỏ)

Kết quả thử (trước → sau khi thêm):

| Năm | BTC – Ridge | BTC – CatBoost | BTC – mô hình chọn |
|---|---|---|---|
| 2020 | 1,611 → 1,746 | 1,307 → 1,353 | 1,611 → 1,746 (Ridge) |
| 2021 | 1,385 → 1,328 | 1,239 → 1,262 | 1,239 → 1,262 |
| 2022 | 1,287 → 1,271 | 1,235 → 1,285 | 1,235 → 1,285 |
| 2023 | 1,400 → 1,324 | 1,162 → 1,182 | 1,162 → 1,182 |
| 2024 | 1,169 → 1,131 | 0,994 → 0,991 | 0,994 → 0,991 |
| 2025 | 1,116 → 1,093 | 0,966 → 0,975 | 0,966 → 0,975 |

MAE và bias theo trạng thái lịch sử (mô hình chọn): HAS_HISTORY 1,149 → 1,180 (bias −0,065 → −0,097);
NEW_STUDENT 1,368 → 1,457 (+0,849 → +0,952); CENSORED_HISTORY 1,353 → 1,360 (−0,035 → −0,103).

**Quyết định:** bỏ `w_*` khỏi đặc trưng mô hình và bỏ nhóm SHAP `assessment`; `w_*` chỉ dùng cho nhóm tham chiếu và phân rã Phase 2.
Sau khi bỏ, MAE trở lại đúng số của Phase 0 ở mọi năm (BTC: 1,611 / 1,239 / 1,235 / 1,162 / 0,994 / 0,966).

Trên dữ liệu BTC, thêm trọng số làm **mô hình được chọn kém đi** ở 5/6 năm (chỉ 2024 tốt hơn 0,003).
Cách giải thích có thể: cơ cấu đổi từ 10/20/70 sang 10/40/50 theo thời gian, nên mô hình ngoài thời gian luôn gặp
cơ cấu ít có trong dữ liệu huấn luyện; năm 2019 phần lớn là lớp một đầu điểm (0/0/100). Demo không đổi vì mọi lớp demo
đều 10/30/60. Đẳng thức SHAP (Phase 1) vẫn đúng: sai số lớn nhất 9·10⁻¹⁶; nhóm `assessment` có |SHAP| TB 0,16 điểm.

### Bias theo năm × nhóm lịch sử (sau khi bỏ `w_*`)

Chi tiết (kèm dòng ALL) ở `reports/bias_by_year.csv`, sinh bằng `scripts/bias_report.py`.
**Dữ liệu BTC** (mô hình được chọn; MAE / bias = điểm thực − kỳ vọng):

| Năm | Trạng thái | n | MAE | Bias |
|---|---|---|---|---|
| 2020 | CENSORED_HISTORY | 334 | 2,18 | -1,27 |
| 2020 | HAS_HISTORY | 4.217 | 1,60 | -0,81 |
| 2020 | NEW_STUDENT | 477 | 1,28 | +0,40 |
| 2021 | CENSORED_HISTORY | 242 | 1,57 | +1,07 |
| 2021 | HAS_HISTORY | 4.460 | 1,03 | +0,24 |
| 2021 | NEW_STUDENT | 556 | 2,75 | +2,70 |
| 2022 | CENSORED_HISTORY | 180 | 1,23 | -0,66 |
| 2022 | HAS_HISTORY | 4.545 | 1,18 | -0,43 |
| 2022 | NEW_STUDENT | 570 | 1,70 | +1,38 |
| 2023 | CENSORED_HISTORY | 266 | 1,09 | +0,21 |
| 2023 | HAS_HISTORY | 4.411 | 1,18 | +0,38 |
| 2023 | NEW_STUDENT | 641 | 1,10 | +0,75 |
| 2024 | CENSORED_HISTORY | 360 | 1,11 | +0,41 |
| 2024 | HAS_HISTORY | 4.828 | 1,00 | -0,03 |
| 2024 | NEW_STUDENT | 756 | 0,88 | +0,11 |
| 2025 | CENSORED_HISTORY | 495 | 1,05 | +0,02 |
| 2025 | HAS_HISTORY | 5.451 | 0,98 | +0,17 |
| 2025 | NEW_STUDENT | 685 | 0,83 | +0,12 |

**Demo** (mô hình được chọn; MAE / bias = điểm thực − kỳ vọng):

| Năm | Trạng thái | n | MAE | Bias |
|---|---|---|---|---|
| 2020 | CENSORED_HISTORY | 12 | 0,68 | +0,35 |
| 2020 | HAS_HISTORY | 948 | 1,16 | +0,75 |
| 2021 | HAS_HISTORY | 960 | 0,83 | +0,02 |
| 2022 | HAS_HISTORY | 960 | 0,84 | +0,18 |
| 2023 | HAS_HISTORY | 960 | 0,84 | -0,14 |
| 2024 | HAS_HISTORY | 960 | 0,87 | +0,03 |

Tân SV được dự báo thấp hơn thực tế rõ nhất ở 2021 (+2,70) và 2022 (+1,38); từ 2024 bias giảm còn khoảng +0,1.

## Phase 1c – Hiệu chỉnh độ lệch theo (năm × nhóm lịch sử) (đo ngày 19/12/2026)

`modeling.calibrate_bias`: sau dự báo ngoài thời gian, mỗi dòng có dự báo được cộng
`calib_offset` = trung bình phần dư (điểm thực − dự báo gốc) của các dòng cùng năm và cùng
`history_status`, **không tính lớp của chính dòng đó** (leave-one-class-out). Ô có < 100 dòng
(`bias_offset_min_rows`) → offset 0; |offset| ≤ 3 (`bias_offset_max`). Dự báo gốc giữ ở
`expected_raw`; `expected = clip(expected_raw + offset, 0, 10)`. SHAP có thêm nhóm
`shap_calibration` (= offset), đẳng thức `shap_baseline + Σ shap_* = expected` vẫn đúng.

Lưu ý phương pháp: offset dùng phần dư **cùng năm** của các lớp khác, nên `expected` không còn
hoàn toàn ngoài thời gian; một lớp không tự kéo offset của mình (kiểm tra trong
`tests/test_calibration.py`), nhưng mặt bằng điểm chung của cả năm/nhóm SV được coi là chuẩn.

### MAE và bias trước → sau (dữ liệu BTC; chi tiết ở `reports/bias_by_year.csv`)

| Năm | Trạng thái | n | MAE trước | Bias trước | MAE sau | Bias sau |
|---|---|---|---|---|---|---|
| 2020 | CENSORED_HISTORY | 334 | 2,18 | -1,27 | 2,31 | +0,07 |
| 2020 | HAS_HISTORY | 4.217 | 1,60 | -0,81 | 1,48 | 0,00 |
| 2020 | NEW_STUDENT | 477 | 1,28 | +0,40 | 1,19 | 0,00 |
| 2021 | CENSORED_HISTORY | 242 | 1,57 | +1,07 | 1,11 | 0,00 |
| 2021 | HAS_HISTORY | 4.460 | 1,03 | +0,24 | 0,98 | 0,00 |
| 2021 | NEW_STUDENT | 556 | 2,75 | +2,70 | 0,92 | 0,00 |
| 2022 | CENSORED_HISTORY | 180 | 1,23 | -0,66 | 1,21 | +0,03 |
| 2022 | HAS_HISTORY | 4.545 | 1,18 | -0,43 | 1,21 | 0,00 |
| 2022 | NEW_STUDENT | 570 | 1,70 | +1,38 | 0,97 | 0,00 |
| 2023 | CENSORED_HISTORY | 266 | 1,09 | +0,21 | 1,10 | +0,02 |
| 2023 | HAS_HISTORY | 4.411 | 1,18 | +0,38 | 1,06 | 0,00 |
| 2023 | NEW_STUDENT | 641 | 1,10 | +0,75 | 0,83 | 0,00 |
| 2024 | CENSORED_HISTORY | 360 | 1,11 | +0,41 | 1,09 | +0,01 |
| 2024 | HAS_HISTORY | 4.828 | 1,00 | -0,03 | 1,01 | 0,00 |
| 2024 | NEW_STUDENT | 756 | 0,88 | +0,11 | 0,88 | 0,00 |
| 2025 | CENSORED_HISTORY | 495 | 1,05 | +0,02 | 1,07 | +0,01 |
| 2025 | HAS_HISTORY | 5.451 | 0,98 | +0,17 | 0,93 | 0,00 |
| 2025 | NEW_STUDENT | 685 | 0,83 | +0,12 | 0,81 | 0,00 |

Mọi ô n ≥ 100 có |bias| ≤ 0,07 sau hiệu chỉnh (yêu cầu ≤ 0,15). MAE tân SV 2021: 2,75 → 0,92;
2022: 1,70 → 0,97. MAE toàn bộ: demo 0,909 → 0,871. Trên demo nhãn và đề xuất không đổi
(vẫn đúng 5/5 lớp tiêm).

### Tác động lên phát hiện và hiệu chỉnh (dữ liệu BTC)

| Chỉ số | Trước | Sau |
|---|---|---|
| Lớp bị gắn cờ | 62 | 56 |
| HIGH_INFLATION | 15 | 4 |
| SUSPICIOUS_DISTRIBUTION | 38 | 43 |
| UNUSUALLY_STEEP | 9 | 9 |
| Lớp đề xuất hiệu chỉnh | 19 | 11 |
| Điểm đề xuất hiệu chỉnh | 882 | 490 |
| SV cần xem xét riêng (ngoài khoảng 95%) | 1.173 | 1.145 |

Phần lớn lớp HIGH_INFLATION trước đây bị đẩy lên vì mô hình dự báo thấp có hệ thống cho cả
năm/nhóm SV (đặc biệt tân SV 2021–2022), không phải vì lớp lệch so với các lớp khác cùng năm.

## Phase 2 – Phân rã chênh lệch cấp lớp (`app/explain.py`, đo ngày 19/12/2026)

`explain(df, sections)` = SHAP (Phase 1) + mô hình thành phần + `decompose_sections`.
Mô hình thành phần CC/KTTX/Thi: Ridge ngoài thời gian giống mô hình HP (≥ 200 dòng train), kèm
cùng offset (năm × nhóm lịch sử) của Phase 1c để phần dư thành phần cùng mặt bằng với `class_part`.
Trọng số tách thành phần: mọi `weight_source` trừ MISSING (config `decomposition_weight_sources`).
Lớp đồ án/thiếu trọng số chỉ tách SV/lớp (`main_cause = CLASS_UNSPLIT`, luôn REVIEW_ONLY).

**Đẳng thức cộng** (sai số lớn nhất, dữ liệu BTC / demo): `ability_part + class_part = gap`
4e-16 / 0; `Σ ability_<nhóm> = ability_part` 4e-15 / 4e-15; `Σ class_<k> + structure + off_formula
= class_part` 2e-16 / 6e-17.

**Demo:** 4 lớp tiêm ±2,0 vào HP (giữ thành phần) → `off_formula`, REVIEW_ONLY (đúng, vì lệch nằm
ngoài công thức trọng số). Lớp đổi cơ cấu sang 10/70/20, không tiêm lệch → `structure` (+0,38),
off_formula −0,12. Kiểm tra thêm ngoài test: +1,5 vào Thi (tính lại HP) → `exam` (+0,63);
+2,0 vào KTTX → `continuous` (+0,43).

**Dữ liệu BTC (877 lớp):** MODEL_DECOMPOSITION 715, RAW_COMPONENTS_ONLY 149, NO_REFERENCE 13.
main_cause: NONE 336, exam 211, ABILITY 122, NO_MODEL 60, off_formula 56, continuous 41,
CLASS_UNSPLIT 38, NO_REFERENCE 13. Trong 4 lớp HIGH_INFLATION: 3 exam, 1 off_formula.
`main_cause` mô tả chênh lệch so với nhóm tham chiếu ở mọi lớp (kể cả NORMAL); chỉ có ý nghĩa
hành động khi lớp bị gắn cờ (Phase 3 thêm điều kiện ADJUST_ALLOWED).

## Thử nghiệm không đưa vào hệ thống chính (Phase R, 19/12/2026)

Quyết định của nhóm: phần phát hiện (dự báo, nhóm tham chiếu, δ, Z, q, tín hiệu, nhãn, EB) giữ **giống hệt** bản gốc
(commit `11ade88`); dự án chỉ thêm lớp giải thích. Các thử nghiệm dưới đây đã đo nhưng **đã hoàn tác** khỏi hệ thống;
số liệu chi tiết ở các mục Phase 0, 1b, 1c phía trên, giữ làm bằng chứng cho phần hạn chế và hướng phát triển.

| Thử nghiệm | Kết quả đo (dữ liệu BTC) | Lý do không dùng |
|---|---|---|
| Phase 0: Ridge điền trung vị + chỉ báo thiếu, đặc trưng tân SV/thiếu lịch sử, chặn lớp `censored_fraction > 0,5`, conformal theo nhóm lịch sử | MAE mô hình chọn giảm ở mọi năm (2020: 1,707 → 1,611; 2023: 1,218 → 1,162); 30/877 lớp đổi nhãn; đề xuất 11 → 16 | Làm đổi kết quả phát hiện so với báo cáo |
| Phase 1c: offset năm × nhóm lịch sử (leave-one-class-out) | Bias tân SV 2021: +2,70 → 0,00; MAE tân SV 2021: 2,75 → 0,92; HIGH_INFLATION 15 → 4; đề xuất 19 → 11 | Đổi nhãn; offset cùng năm làm mất khả năng phát hiện lạm phát chung của cả năm |
| Phase 1b: thêm `w_*` vào đặc trưng mô hình | MAE mô hình chọn xấu đi ở 5/6 năm (2020: 1,611 → 1,746; 2022: 1,235 → 1,285) | Kém hơn; cơ cấu đổi theo thời gian |
| Phase 1b: nhóm tham chiếu cùng cơ cấu, lớp MISSING chỉ tầng 1 và 3, DATA_QUALITY_REVIEW do thiếu cơ cấu | Cùng các thay đổi trên: HEAD trước Phase R có 58 lớp DATA_QUALITY_REVIEW (gốc 22) | Đổi nhóm tham chiếu và nhãn |

**Giữ lại (chỉ phục vụ giải thích):** suy cơ cấu trọng số, cờ `peer_scheme_mixed` (nay chỉ là cờ: nhóm tham chiếu có lớp
khác cơ cấu), phân rã Phase 2, điều kiện nguyên nhân Phase 3, rào an toàn Phase 4. `history_status` vẫn được tính để thông tin.

**Kiểm tra sau hoàn tác (dữ liệu BTC, so với `11ade88` bằng `git worktree`):** nhãn 877/877 lớp trùng; δ, Z, q, A, λ,
mức dịch EB và độ lệch chuẩn hậu nghiệm trùng tuyệt đối (sai khác lớn nhất 0). ADJUSTMENT_PROPOSED: gốc 11 → nay 9;
2 lớp bị chặn đều do điều kiện nguyên nhân (main_cause = off_formula); không lớp mới nào được đề xuất; 875 lớp còn lại giữ
nguyên trạng thái. 8 SV giữ điểm gốc do THRESHOLD_EXCEPTION, 46 điểm BOUNDARY_CLIPPED; max_distance_error = 0.
Thời gian pipeline: 124 s (gốc 87 s; phần thêm là SHAP và mô hình thành phần).

## Phase 2b mục B – Phân rã theo đẳng thức dữ liệu (đo ngày 19/12/2026)

Lớp có cơ cấu: `score = Σ w_k·comp_k + formula_resid`, `comp_k = exp_k + resid_k`; off_formula = chênh lệch
TB phần dư công thức (khi nhóm tham chiếu cùng cơ cấu), không còn chứa sai khác giữa các mô hình.
Mô hình thành phần (chỉ ở lớp giải thích) dùng Ridge điền trung vị + chỉ báo thiếu: với điền 0, phần dư
Thi/KTTX tăng ~0,7 điểm theo mỗi điểm `prior_mean` (demo), khiến lớp SV giỏi bị đọc là "lệch ở Thi".
Phần phát hiện vẫn dùng mô hình HP gốc.

Dữ liệu BTC: đẳng thức gap / nhóm SHAP / các phần của lớp sai số ≤ 4·10⁻¹⁵; off_formula = chênh lệch phần dư
công thức ở 426 lớp cùng cơ cấu (sai số ≤ 4·10⁻¹⁵); trung vị |off_formula| lớp DECLARED 0,0071 (522 lớp).
main_cause: NONE 356, exam 221, ABILITY 117, NO_MODEL 62, continuous 56, CLASS_UNSPLIT 36, NO_REFERENCE 14,
off_formula 11 (trước 56), structure 3, attendance 1. Nhãn 877/877 vẫn trùng bản gốc. ADJUSTMENT_PROPOSED 8/11;
3 lớp bị chặn có main_cause NONE (2) và ABILITY (1); 11 SV THRESHOLD_EXCEPTION.
