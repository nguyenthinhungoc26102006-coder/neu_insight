# SPEC – Bổ sung XAI và rào an toàn (theo báo cáo mục 2.6, 3.2, 3.4, 5.1b)

Làm lần lượt Phase 0 → 5. Mỗi Phase phải qua kiểm tra của nó trước khi sang Phase sau.
Ký hiệu: s = lớp, g = nhóm tham chiếu của s (lấy từ `detection.ReferenceIndex(sections).peers(row)`,
đã loại chính lớp s). Mọi số là thang 10.

---
## Phase R – HOÀN TÁC: phần phát hiện giữ nguyên như báo cáo ban đầu (ƯU TIÊN, làm ngay)

**Quyết định của nhóm:** phát hiện bất thường (dự báo, nhóm tham chiếu, δ, Z, q, tín hiệu, nhãn, EB) phải
**giống hệt** bản gốc (commit trước Phase 0). Dự án chỉ **thêm** lớp giải thích. Các phần bên dưới đánh
dấu [HOÀN TÁC] không còn hiệu lực; Phase 2b mục A (chẩn đoán) bỏ.

Hoàn tác:
1. **Phase 0:** `modeling.py` về cách cũ (điền 0, không missing indicator, không `is_new_student`,
   `is_censored_history`); bỏ chặn `censored_fraction`; khoảng conformal về cách cũ (không tách nhóm).
   Có thể giữ cột `history_status` chỉ để thông tin (không dùng trong mô hình/quyết định).
2. **Phase 1c:** bỏ offset năm × nhóm; `expected` = dự báo gốc. Bỏ nhóm SHAP `calibration`.
3. **Phase 1b (phần phát hiện):** nhóm tham chiếu 4 tầng như bản gốc, KHÔNG ràng buộc cùng cơ cấu;
   bỏ luật lớp MISSING chỉ dùng tầng 1 và 3; bỏ DATA_QUALITY_REVIEW do thiếu cơ cấu; bỏ chặn
   `peer_scheme_mixed` (vẫn tính cờ này để giải thích).
4. SHAP (Phase 1): nhóm đặc trưng về như bản gốc (5 nhóm, không có cột chỉ báo thiếu).

Giữ lại (chỉ phục vụ giải thích / góp ý GVHD):
- Đọc trọng số + suy cơ cấu cho lớp trống (DECLARED/COURSE_TERM_FILLED/SINGLE_SCORE/VERIFIED_MATCH/MISSING).
- Phân rã Phase 2 (dùng mô hình thành phần **không** có offset 1c), khoản `class_structure` – nay khác 0
  thường xuyên hơn vì nhóm tham chiếu có thể lẫn cơ cấu; main_cause `structure` → REVIEW_ONLY.
- Phase 2b mục B (phân rã theo đẳng thức dữ liệu) – chỉ ảnh hưởng phần giải thích.
- Phase 3: `shift_from_<k>`, CLASS_UNSPLIT; điều kiện nguyên nhân sẽ được thay bằng Phase 3b.
- Phase 4: rào ngưỡng đạt 4,5, BOUNDARY_CLIPPED, ZERO_KEPT, kiểm tra bảo toàn khoảng cách.

**Kiểm tra (bắt buộc, dữ liệu thật, chỉ in số tổng hợp):**
- So với commit gốc (dùng `git worktree`): nhãn của 877 lớp **trùng 100%**; δ, Z, q, A, λ trùng (sai số < 1e-9).
- ADJUSTMENT_PROPOSED: bằng bản gốc **trừ** các lớp bị chặn bởi điều kiện nguyên nhân; in số lớp bị chặn
  theo main_cause. Số SV bị THRESHOLD_EXCEPTION.
- pytest đạt; đẳng thức SHAP và đẳng thức phân rã vẫn đúng.

Ghi vào BENCHMARK_AND_VALIDATION.md (mục "Thử nghiệm không đưa vào hệ thống chính"): kết quả đã đo của
Phase 0 (MAE trước/sau), Phase 1c (bias tân SV 2021: +2,70; MAE 2,75 → 0,92; HIGH_INFLATION 15 → 4) và
thêm trọng số vào mô hình (MAE xấu đi) – làm bằng chứng cho phần hạn chế và hướng phát triển của báo cáo.

---
## [HOÀN TÁC – xem Phase R] Phase 0 – Sinh viên chưa có lịch sử điểm

Vấn đề hiện tại: Ridge điền 0 cho đặc trưng lịch sử bị khuyết rồi mới chuẩn hóa → méo thống kê
chuẩn hóa và hạ điểm kỳ vọng của SV chưa có lịch sử (~0,4 điểm trên dữ liệu demo).

**Bước 0 – Đo hiện trạng (ghi ra `reports/`, chưa sửa):** trên dữ liệu thật và demo, đếm số dòng/tỷ lệ
`prior_count == 0` theo năm học và theo khóa; MAE và trung bình phần dư (bias) theo năm, tách
nhóm có/không có lịch sử. Lưu kết quả để so sánh sau khi sửa.

1. **Trạng thái lịch sử mỗi dòng** (`engine.py`, cột `history_status`):
   - Năm vào trường: parse số khóa từ `cohort` ("K61" → 61), `entry_year = 1958 + số khóa`
     (khai báo `cohort_entry_offset = 1958` trong config). **Kiểm chứng trên dữ liệu:** với các khóa
     ≥ K61, năm học sớm nhất xuất hiện phải bằng entry_year; nếu lệch thì báo lại, không tự đoán.
   - `HAS_HISTORY`: prior_count > 0.
   - `NEW_STUDENT`: prior_count == 0 và year_start == entry_year (tân SV thật).
   - `CENSORED_HISTORY`: prior_count == 0 và (year_start > entry_year hoặc entry_year < năm đầu dữ liệu),
     tức SV đã học trước đó nhưng lịch sử nằm ngoài dữ liệu. Không parse được khóa → CENSORED_HISTORY.
   - Thêm cờ `history_truncated = entry_year < năm đầu dữ liệu` (lịch sử có nhưng bị cắt một phần).
2. **Mô hình** (`modeling.py`):
   - Ridge: thay `SimpleImputer(fill_value=0)` bằng `SimpleImputer(strategy="median", add_indicator=True)`.
   - Thêm 2 đặc trưng số 0/1 cho cả Ridge và CatBoost: `is_new_student`, `is_censored_history`.
   - CatBoost giữ NaN như cũ.
3. **Điều kiện cấp lớp** (`detection.py`/`remediation.py`): tính `censored_fraction` của lớp. Nếu
   `censored_fraction > 0.5` (config `max_censored_fraction_for_adjustment`) → không được
   ADJUSTMENT_PROPOSED, chỉ REVIEW_REQUIRED với ghi chú "Hơn nửa lớp thiếu lịch sử điểm trong dữ liệu".
   Lớp toàn tân SV (NEW_STUDENT) KHÔNG bị chặn, vì nhóm tham chiếu cùng môn cùng kỳ cũng là tân SV.
4. **Khoảng conformal theo nhóm** (`remediation.py`): bán kính tính riêng theo
   (nhóm môn × has_history), lùi về (has_history) rồi toàn cục khi nhóm có < 100 bản ghi hiệu chuẩn;
   ghi `pi_group` để biết dùng bán kính nào.
5. **Giải thích:** `history_status` của lớp được tóm tắt vào summary và anomalies.csv
   (`new_student_fraction`, `censored_fraction`); Phase 1 xếp cột chỉ báo thiếu vào nhóm SHAP `experience`.
6. **Benchmark:** chạy lại Bước 0 sau khi sửa, ghi bảng trước/sau (MAE theo năm, MAE và bias theo
   history_status) vào `BENCHMARK_AND_VALIDATION.md`.

**Kiểm tra:** test hiện có vẫn đạt; trên demo, MAE mỗi năm 2020–2024 không tăng (tham chiếu đo
trước: 1,43 / 1,01 / 1,06 / 1,01 / 1,01); |bias| của nhóm không có lịch sử giảm so với trước;
lớp có censored_fraction > 0,5 không bao giờ ADJUSTMENT_PROPOSED.

---
## Phase 1 – SHAP cho điểm kỳ vọng (file mới `app/explain.py`)

Hàm `explain_predictions(df) -> df` thêm cột cho các dòng có `expected`:
- Với mỗi năm Y có dự báo: dựng lại đúng mô hình đã chọn (`model_name`), cùng dữ liệu train
  (năm < Y), cùng tham số như `modeling.py` (tái dùng `_ridge()`, `_feature_table()`, `CAT`, `NUM`).
- Ridge – SHAP chính xác: biến đổi X bằng bước tiền xử lý của pipeline, mu = trung bình trên tập
  train, `phi = (Xt - mu) * coef`; cộng các cột one-hot về biến gốc (tên `cat__<biến>_...`).
- CatBoost: `model.get_feature_importance(Pool(X, cat_features=CAT), type="ShapValues")`.
- Cộng SHAP theo nhóm và ghi cột `shap_<nhóm>`:
  - `ability`: prior_mean, prior_std, prior_group_mean
  - (nhóm `assessment` đã bỏ – xem Phase 1b mục 3)
  - `experience`: prior_count, prior_group_count, prior_credits, is_new_student,
    is_censored_history, và các cột chỉ báo thiếu (`num__missingindicator_*`) của Phase 0
  - `course`: course, group, credits, ep, project
  - `cohort`: cohort, faculty
  - `time`: year_start, semester
- `shap_baseline = expected - tổng SHAP` (gồm intercept và phần cắt [0,10]) để tổng luôn khớp.

**Kiểm tra:** với mọi dòng, `shap_baseline + sum(shap_*) == expected` (sai số < 1e-6).

---
## Phase 1b – Cơ cấu trọng số (phần nhóm tham chiếu và DATA_QUALITY đã [HOÀN TÁC – xem Phase R]) (làm sau Phase 1, trước Phase 2)

Bối cảnh: các năm đầu dùng 10/20/70, các năm sau dùng 10/40/50. Trọng số **chỉ lấy từ cột
`Cơ cấu trọng số suy ra (CC/KTTX/Thi, %)` của file tải lên**, không tự ước lượng.

1. **Trọng số cấp lớp** (`engine.py`): parse cột trọng số (chuẩn hóa tổng = 1) → `w_attendance`,
   `w_continuous`, `w_exam` cho mỗi dòng và `weight_scheme` dạng chuỗi chuẩn hóa ("10/40/50").
   - Mỗi lớp phải có đúng 1 scheme; nhiều scheme trong một lớp → lớp bị `DATA_QUALITY_REVIEW`
     (ghi lý do "nhiều cơ cấu trọng số trong cùng lớp").
   - **Bối cảnh dữ liệu (đã kiểm tra):** cột này do BTC *suy ngược* từ điểm, không phải trọng số
     chính thức; để trống khi < 80% dòng khớp. 355/877 lớp trống (cả lớp, không có lớp trống một phần,
     không lớp nào có 2 scheme). 11 scheme khác nhau; chuyển 10/20/70 → 10/40/50 từ HK2 2021-22.
     Lớp có khai báo khớp công thức rất tốt (0,3% dòng lệch > 0,15).
   - **Lớp thiếu trọng số** – chỉ chọn trong các scheme BTC đã dùng, không ước lượng tự do (không NNLS).
     Config `weight_inference = "verified"` (mặc định) hoặc `"declared_only"` (chỉ bỏ bước 2 và 3;
     bước 1 vẫn chạy vì đó là dữ liệu BTC khai báo ở lớp cùng môn cùng kỳ).
     0. (Bỏ qua – đã đo, số liệu ở mục Bối cảnh ở trên.)
     1. Cùng môn + cùng năm học + cùng học kỳ có đúng 1 scheme khai báo → `COURSE_TERM_FILLED`
        (chỉ nhận nếu kiểm tra khớp ở bước 3 cũng đạt). KHÔNG lấy từ năm học khác.
     2. **Lớp một đầu điểm:** chỉ có Thi (hoặc chỉ có CC) và HP = thành phần đó (|lệch| ≤ 0,05) ở ≥ 95%
        dòng có HP → scheme 0/0/100 (hoặc 100/0/0), `weight_source = SINGLE_SCORE`.
        (Dữ liệu: 114 lớp chỉ Thi khớp 98,4% dòng; 54 lớp chỉ CC khớp 99,7%, gần như toàn đồ án.)
     3. **Lớp đủ 3 thành phần:** thử các scheme đã khai báo ở lớp khác **cùng năm học**; chọn scheme có
        tỷ lệ dòng |HP − Σw·comp| > 0,15 nhỏ nhất (thành phần trống tính là 0); chấp nhận nếu tỷ lệ đó
        ≤ 5% (ngưỡng hiệu chuẩn: 516/522 lớp khai báo đạt) → `VERIFIED_MATCH`. (Dữ liệu: ~132 lớp đạt.)
     4. Còn lại → `MISSING`. Lớp có ô khai báo → `DECLARED`.
     - Ghi `weight_match_rate` của mọi lớp (kể cả DECLARED) để minh bạch.
   - **Đồ án/thực tập/khóa luận** (cột "Là đồ án…" = Có): điểm do GVHD chấm theo từng SV, thường chỉ
     có Thi và HP. Không tách theo thành phần, không bao giờ ADJUSTMENT_PROPOSED (chỉ REVIEW_REQUIRED),
     nhóm tham chiếu chỉ gồm lớp đồ án (giữ nguyên ràng buộc cờ đồ án ở mọi tầng).
   - Lớp `MISSING`: nhóm tham chiếu chỉ dùng tầng 1 (cùng môn, cùng năm, cùng kỳ) và tầng 3
     (cùng nhóm môn, cùng năm); không được ADJUSTMENT_PROPOSED (REVIEW_REQUIRED, ghi chú
     "thiếu cơ cấu trọng số"). Lớp có > 50% dòng có điểm mà thiếu trọng số → `DATA_QUALITY_REVIEW`.
   - Ghi `reports/weight_audit.csv` (mỗi lớp: năm, kỳ, môn, đồ án, weight_scheme, weight_source,
     weight_match_rate). Trong chat chỉ tóm tắt số lớp theo weight_source, KHÔNG in bảng.
2. **Nhóm tham chiếu cùng cơ cấu** (`detection.ReferenceIndex`): ở cả 4 tầng chỉ lấy lớp có cùng
   `weight_scheme`. Nếu không tầng nào đủ ≥ 2 lớp cùng scheme → chạy lại 4 tầng không ràng buộc
   scheme và gắn `peer_scheme_mixed = True`. Lớp thiếu scheme được ghép như cũ (không ràng buộc).
3. **[ĐÃ QUYẾT – không dùng]** Đưa `w_*` vào đặc trưng mô hình: đã thử, MAE trên dữ liệu thật xấu đi ở
   5/6 năm (vd 2020: 1,61 → 1,75; 2022: 1,235 → 1,285) và bias tân SV tăng (+0,85 → +0,95). Lý do:
   cơ cấu đổi theo thời gian nên mô hình học-từ-quá-khứ gặp cơ cấu hiếm. → Bỏ `w_*` khỏi đặc trưng
   và bỏ nhóm SHAP `assessment`; `w_*` chỉ dùng cho nhóm tham chiếu (bước 2) và phân rã Phase 2.
   Ghi kết quả thử nghiệm âm này vào BENCHMARK_AND_VALIDATION.md.
4. **Cô lập test:** pytest không được ghi vào `output/` hay `reports/` thật – dùng thư mục tạm
   (`tmp_path`/biến môi trường cho thư mục output).
5. Benchmark bias theo năm × (NEW_STUDENT / HAS_HISTORY / CENSORED_HISTORY), mô hình được chọn,
   ghi `reports/bias_by_year.csv`; chat chỉ in bảng tổng hợp ≤ 25 dòng (năm × nhóm: n, MAE, bias).

**Kiểm tra:** test cũ đạt; đẳng thức SHAP của Phase 1 vẫn đúng (sau khi bỏ `assessment`); với lớp không có
`peer_scheme_mixed`, mọi lớp tham chiếu cùng `weight_scheme`; báo số lớp bị `peer_scheme_mixed` (1 dòng).
Hiển thị cho người dùng: thêm weight_scheme, weight_source, weight_match_rate vào anomalies.csv,
summary.json (đếm theo weight_source) và trang chi tiết lớp (1 dòng chữ).

---
## [HOÀN TÁC – xem Phase R] Phase 1c – Hiệu chỉnh độ lệch theo (năm × nhóm lịch sử) (làm đầu phiên Phase 2)

Bối cảnh (dữ liệu thật, bias = điểm thực − kỳ vọng): tân SV bị dự báo thấp hơn nhóm có lịch sử
cùng năm: 2020 +1,21; 2021 +2,46; 2022 +1,81; 2023 +0,37; 2024 +0,14; 2025 −0,05. Nguyên nhân:
mô hình học-từ-quá-khứ có quá ít tân SV các năm trước. Làm méo phần E/C ở Phase 2 và khoảng 95%.

1. Sau `out_of_time_predictions`, với mỗi dòng có dự báo: nhóm h = history_status
   (NEW_STUDENT / HAS_HISTORY / CENSORED_HISTORY), năm Y.
   `offset(Y, h, s)` = trung bình phần dư của các dòng cùng (Y, h) **thuộc lớp khác s**
   (leave-one-class-out). Chỉ áp dụng khi số dòng dùng để tính ≥ 100 (config `bias_offset_min_rows`);
   không đủ → offset = 0. Giới hạn |offset| ≤ 3.
2. `expected_raw` = dự báo gốc của mô hình (giữ lại); `expected = clip(expected_raw + offset, 0, 10)`;
   `residual = score − expected`. Mọi bước sau (δ, EB, conformal, Phase 2) dùng `expected` mới.
3. SHAP: thêm nhóm `calibration` = offset (nhãn "Hiệu chỉnh theo năm và nhóm SV");
   `shap_baseline` tính lại để `shap_baseline + Σ shap_* == expected` vẫn đúng.
4. Ghi `reports/bias_by_year.csv` trước/sau (n, MAE, bias theo năm × nhóm), chat chỉ in bảng tổng hợp
   có cột n. Ghi tóm tắt vào BENCHMARK_AND_VALIDATION.md.

**Đã làm (commit 3cada44):** bias mọi ô n ≥ 100 ≤ 0,07; HIGH_INFLATION 15 → 4, đề xuất hiệu chỉnh 19 → 11
trên dữ liệu thật. **Hạn chế phải ghi trong báo cáo:** offset lấy từ lớp khác cùng năm nên hệ thống phát hiện
lớp lệch so với các lớp cùng năm, không phát hiện lạm phát chung của cả một năm.

**Kiểm tra:** sau hiệu chỉnh, |bias| mỗi ô (năm × nhóm, n ≥ 100) ≤ 0,15; MAE tân SV 2021–2022 giảm;
đẳng thức SHAP đúng; test hiện có đạt; một lớp tiêm +2,0 trong test không tự kéo offset của chính nó
(nhờ leave-one-class-out).

---
## Phase 2 – Phân rã chênh lệch cấp lớp (`app/explain.py`)

1. **Mô hình thành phần:** với mỗi k ∈ {attendance, continuous, exam}, huấn luyện Ridge ngoài thời
   gian giống hệt mô hình điểm HP (cần ≥ 200 dòng train) → cột `exp_<k>`; phần dư `comp - exp_<k>`.
2. **Trọng số lớp:** dùng `w_*` từ Phase 1b (chỉ DECLARED). Lớp `weight_source = MISSING` →
   chỉ tách gap = ability_part + class_part, không tách theo thành phần, câu giải thích ghi rõ
   "thiếu cơ cấu trọng số". Không dùng NNLS.
3. **Phân rã** (chỉ dùng dòng có score và expected; mốc tham chiếu = trung bình các chỉ số cấp lớp
   của các lớp tham chiếu, dùng trung bình để các phần cộng đúng):
   - `gap = mean(score)_s - mean(score)_g`
   - `ability_part = mean(expected)_s - mean(expected)_g` ; `class_part = gap - ability_part`
   - `ability_<nhóm> = mean(shap_<nhóm>)_s - mean(shap_<nhóm>)_g` (cả baseline)
   - `class_<k> = w_k,s * (mean resid_k,s - mean resid_k,g)`
   - Khoản cơ cấu (chỉ khác 0 khi `peer_scheme_mixed`):
     `class_structure = sum_k (w_k,s - mean w_k,g) * mean comp_k,g`
     (mean comp_k,g = điểm thành phần thô TB của nhóm tham chiếu); nhãn "Khác cơ cấu trọng số".
   - `class_off_formula = class_part - sum(class_<k>) - class_structure`
   - Kiểm tra dòng: |score − Σ w_k·comp_k| > 0,15 (làm tròn) → đếm `n_formula_mismatch` của lớp.
   - Nếu lớp không có dự báo (≥ 8 dòng) hoặc < 2 lớp tham chiếu có dự báo → chế độ
     `RAW_COMPONENTS_ONLY`: `gap` theo điểm thô, `ability_part = NaN`,
     `class_<k> = w_k,s * (mean comp_k,s - mean comp_k,g)`, phần còn lại vào off_formula.
   - `explain_status` = MODEL_DECOMPOSITION / RAW_COMPONENTS_ONLY / NO_REFERENCE.
4. **Nguyên nhân chính `main_cause`** (ngưỡng mới trong config: `explain_min_gap = 0.25`):
   - |gap| < 0.25 → `NONE`
   - |class_part| < 0.25 hoặc |ability_part| ≥ 2·|class_part| → `ABILITY`
   - ngược lại → thành phần có |giá trị| lớn nhất trong {exam, continuous, attendance, structure, off_formula}
   - `structure` → hành động REVIEW_ONLY, câu đề xuất "Chênh lệch chủ yếu do khác cơ cấu trọng số
     so với lớp tham chiếu; không phải lỗi chấm, không hiệu chỉnh".
   - RAW_COMPONENTS_ONLY và lớp không NORMAL → `NO_MODEL` (trừ khi lớn nhất là off_formula)
5. **Hành động `recommended_action`:** ABILITY/NONE → NO_ADJUSTMENT; exam, continuous →
   ADJUST_ALLOWED; attendance, off_formula, NO_MODEL → REVIEW_ONLY. Lớp đồ án hoặc weight_source
   MISSING → luôn REVIEW_ONLY. Câu đề xuất dùng đặc điểm chấm của BTC: KTTX do giảng viên tự chấm →
   "rà soát tiêu chí chấm quá trình của giảng viên"; Thi do hai giảng viên chấm, dữ liệu không ghi hình
   thức thi → "rà soát đề thi/hình thức thi và đáp án".
6. **Câu giải thích `xai_explanation`** (tiếng Việt, sinh từ số), mẫu:
   "Lớp lệch +1,40 điểm so với TB nhóm tham chiếu. Trong đó +0,30 do bản thân SV và +1,10 do lớp.
   Yếu tố SV lớn nhất: Năng lực nền +0,25. Phần do lớp: Thi +0,85; KTTX +0,20; CC +0,03;
   ngoài công thức +0,02. Lệch chủ yếu ở điểm THI. Đề xuất: rà soát đề thi, đáp án, chấm thi."

**Quyết định đã duyệt (commit a7984f5):**
- Tách theo thành phần cho mọi lớp có trọng số (DECLARED, COURSE_TERM_FILLED, VERIFIED_MATCH, SINGLE_SCORE);
  config `decomposition_weight_sources`. Lớp VERIFIED_MATCH: câu giải thích ghi "(cơ cấu kiểm chứng từ điểm)".
- Mô hình CC/KTTX/Thi dùng cùng hiệu chỉnh năm × nhóm (Phase 1c) như mô hình HP.
- Nhãn nguyên nhân `CLASS_UNSPLIT` cho lớp đồ án và lớp MISSING: luôn REVIEW_ONLY, câu giải thích nêu lý do
  ("đồ án chấm theo từng SV" / "thiếu cơ cấu trọng số").
- Kết quả dữ liệu thật (877 lớp): NONE 336, exam 211, ABILITY 122, NO_MODEL 60, off_formula 56, continuous 41.

**Kiểm tra:** `ability_part + class_part == gap`; `sum(ability_<nhóm>) == ability_part`;
`sum(class_<k>) + class_structure + class_off_formula == class_part` (sai số < 1e-6).
Test thêm: một lớp 10/40/50 so với nhóm toàn 10/20/70 (ép `peer_scheme_mixed`), không tiêm lệch
→ main_cause ∈ {structure, ABILITY, NONE}, không phải off_formula.

---
## Phase 2b – Sửa phân rã theo đẳng thức dữ liệu + chẩn đoán vì sao 0 lớp được hiệu chỉnh

**Vấn đề:** dữ liệu thật cho 56 lớp có main_cause = off_formula, trong khi lớp có trọng số khai báo chỉ
0,3% dòng lệch công thức > 0,15. off_formula hiện = class_part (mô hình HP) − Σ class_k (3 mô hình thành
phần) nên đang chứa **sai khác giữa các mô hình**, không phải lệch công thức thật → chặn oan hiệu chỉnh.

**A. [BỎ – xem Phase R] Chẩn đoán (làm TRƯỚC khi sửa, chỉ ghi số tổng hợp vào `reports/`, chat in ≤ 30 dòng):**
1. `reports/label_transition.csv`: chạy pipeline ở commit trước Phase 0 bằng `git worktree` (không đổi
   working tree hiện tại) và ở HEAD; bảng đếm 877 lớp theo (nhãn cũ × nhãn mới), kèm số ADJUSTMENT_PROPOSED.
1b. `reports/label_timeline.csv`: dùng `git worktree`, chạy pipeline trên dữ liệu thật ở từng mốc –
   trước Phase 0, sau Phase 0, sau 1b, sau 1c (3cada44), sau 2 (a7984f5), HEAD (sau 3–4). Mỗi mốc 1 dòng:
   số lớp theo từng nhãn, số ADJUSTMENT_PROPOSED, số lớp bị chặn bởi từng điều kiện mới
   (censored_fraction, cơ cấu MISSING, đồ án, main_cause, peer_scheme_mixed). In bảng này ra chat (≤ 8 dòng).
2. `reports/adjustment_funnel.csv`: các lớp có nhãn HIGH_INFLATION/UNUSUALLY_STEEP ở bản cũ hoặc mới, hoặc
   từng ADJUSTMENT_PROPOSED ở bất kỳ commit nào từ Phase 0: mã lớp, năm, nhãn cũ/mới, δ, Z, q, A,
   evidence_quality, n_predicted, gap, ability_part, class_part, class_<k>, class_structure,
   class_off_formula, main_cause, weight_source, peer_scheme_mixed, is_project, và
   `first_failed_condition` (điều kiện đầu tiên trượt theo đúng thứ tự trong remediation).
   In ra chat: bảng đếm theo first_failed_condition.

**B. Sửa phân rã (`explain.py`) – thay công thức Phase 2 mục 3 bằng đẳng thức dữ liệu:**
- Mỗi dòng: `formula_resid = score − Σ_k w_k · comp_k` (thành phần trống = 0), từ dữ liệu, không mô hình.
- Với lớp có trọng số, peers cùng scheme (không peer_scheme_mixed):
  - `ability_part = Σ_k w_k,s · (mean exp_k,s − mean exp_k,g)` (exp_k đã có hiệu chỉnh Phase 1c)
  - `class_<k> = w_k,s · (mean resid_k,s − mean resid_k,g)`
  - `class_off_formula = mean formula_resid_s − mean formula_resid_g`
  - `gap = ability_part + Σ class_<k> + class_off_formula` (đẳng thức đúng tuyệt đối)
  - `class_part = gap − ability_part`. Dùng chung tập dòng có đủ score và exp_k cho cả lớp và peers.
- peer_scheme_mixed: thêm `class_structure = Σ_k (w_k,s − mean w_k,g) · mean comp_k,g` và đặt
  ability/class theo w_k,s như trên (đã bị chặn hiệu chỉnh ở Phase 3 nên chỉ phục vụ giải thích).
- SHAP cho phần SV: `ability_<nhóm> = Σ_k w_k,s · (mean shap_k,<nhóm>,s − mean shap_k,<nhóm>,g)` từ SHAP
  của 3 mô hình thành phần (Ridge tuyến tính nên cộng chính xác); cần SHAP cho mô hình thành phần.
- Lớp không có trọng số / đồ án: giữ cách cũ (mô hình HP, CLASS_UNSPLIT).
- δ, Z, nhãn, EB vẫn dùng mô hình HP như cũ (không đổi phần phát hiện).

**Kiểm tra:** đẳng thức trên đúng (< 1e-9); với lớp DECLARED, phân bố |class_off_formula| có trung vị
< 0,05; đếm lại main_cause; chạy lại 2 bảng ở mục A trên HEAD mới và báo số ADJUSTMENT_PROPOSED.
Nếu vẫn 0: báo bảng first_failed_condition để nhóm quyết định nới điều kiện nào (không tự nới).

---
## Phase 3b – Hiệu chỉnh theo phần + làm sạch dữ liệu (đã duyệt; làm SAU Phase R và Phase 2b mục B)

Thay quy tắc bật/tắt "main_cause ∈ {exam, continuous}" của Phase 3 bằng xử lý theo 3 nguyên nhân trong đề bài:
độ khó đề (Thi), tiêu chí chấm không đồng nhất (KTTX, CC), sai lệch dữ liệu (ngoài công thức).

1. **Dịch điểm theo phần** (lớp đủ các điều kiện thống kê như bản gốc: nhãn có hướng, MODEL_RESIDUAL,
   bằng chứng, |δ̂| > 0,35, |δ̂| > 1,645·SD_post):
   - `grading_part = class_exam + class_continuous + class_attendance`
   - Nếu `class_part` và `grading_part` cùng dấu với δ̂ và |grading_part| ≥ 0,25:
     `applied_shift = clip(δ̂ · grading_part / class_part, −1,5, +1,5)`; nếu |class_part| < 0,25 hoặc
     ngược dấu → không dịch (REVIEW_REQUIRED, ghi lý do).
   - `shift_from_<k> = applied_shift · class_<k> / grading_part` cho k ∈ {exam, continuous, attendance}
     (tổng = applied_shift). Không dịch phần `class_structure` và `class_off_formula`.
   - Lớp đồ án, lớp MISSING (CLASS_UNSPLIT), main_cause ∈ {ABILITY, NONE, structure}: không dịch.
2. **Làm sạch dữ liệu – `DATA_CORRECTION_PROPOSED`** (độc lập với nhãn bất thường; chỉ lớp có weight_source
   ∈ {DECLARED, COURSE_TERM_FILLED, VERIFIED_MATCH}, không áp dụng đồ án/SINGLE_SCORE):
   - Dòng có đủ thành phần theo cơ cấu và |score − Σ w·comp| > 0,15 → `corrected_score = round(Σ w·comp, 1)`,
     `record_status = DATA_CORRECTION_PROPOSED`, ghi lý do "Điểm HP không khớp công thức CC/KTTX/Thi".
   - Thành phần trống (không phải điểm 0) → không đề xuất (không đoán điểm thiếu). Điểm 0 do vắng thi giữ nguyên.
   - Nếu lớp cũng được dịch điểm: áp dụng làm sạch trước, dịch sau; ghi cả hai cột.
   - summary.json: số dòng và số lớp DATA_CORRECTION_PROPOSED.
3. Rào an toàn Phase 4 áp dụng cho điểm cuối cùng (ngưỡng đạt 4,5, BOUNDARY_CLIPPED, ZERO_KEPT, bảo toàn
   khoảng cách – kiểm tra trên phần dịch điểm, không tính dòng được làm sạch).
4. Câu giải thích: "Đề xuất giảm 1,26 điểm (từ Thi 1,07; KTTX 0,16; CC 0,03). Không dịch phần ngoài công thức
   (−0,14) và phần khác cơ cấu."

**Kiểm tra:** test tiêm +1,5 vào Thi → dịch ≈ λ·1,05 (trong giới hạn); tiêm vào HP (giữ thành phần) → không
dịch, các dòng bị tiêm được DATA_CORRECTION_PROPOSED với corrected_score = điểm trước khi tiêm; tiêm vào CC → có
dịch (phần CC); lớp SV giỏi → không dịch. So với bản gốc trên dữ liệu thật: nhãn không đổi; in số lớp dịch điểm,
mức dịch trung bình so với δ̂ gốc, số dòng/lớp DATA_CORRECTION_PROPOSED.

---
## Phase 3 – Hiệu chỉnh theo nguyên nhân (`app/remediation.py`) [điều kiện nguyên nhân thay bởi Phase 3b]

- Thứ tự trong `pipeline.py`: predictions → detect_sections → **explain** → adjust_grades → tci.
- Thêm điều kiện thứ 5 cho ADJUSTMENT_PROPOSED: `recommended_action == "ADJUST_ALLOWED"`.
  Nếu lớp đủ 4 điều kiện cũ nhưng không đạt điều kiện này → REVIEW_REQUIRED, ghi chú
  "Nguyên nhân chính không phải thành phần chấm điểm hợp lệ: chỉ rà soát".
- Phân bổ mức dịch: `shift_from_<k> = applied_shift * class_<k> / class_part` (k gồm off_formula);
  tổng = applied_shift.
- Đưa `main_cause`, `recommended_action`, `xai_explanation`, các cột phân rã vào anomalies.csv.

**Kiểm tra:** lớp có main_cause ∉ {exam, continuous} không bao giờ ADJUSTMENT_PROPOSED.
**Bổ sung sau Phase 3–4 (đã duyệt các quyết định của Claude Code):** lớp `peer_scheme_mixed = True`
không được ADJUSTMENT_PROPOSED (δ đã lẫn hiệu ứng cơ cấu) → REVIEW_REQUIRED, ghi chú "nhóm tham chiếu khác
cơ cấu trọng số". `shift_from_<k>` gồm cả structure (đúng).

---
## Phase 4 – Rào an toàn và kiểm chứng bảo toàn (`app/remediation.py`, `config.py`)

- `pass_threshold = 4.5` trong config (theo mô tả dữ liệu của BTC: đạt học phần khi từ 4,5;
  ≥ 4,0 chỉ giữ để so với cách tính cũ).
- Không tự vượt ngưỡng đạt theo cả hai chiều: nếu (raw ≥ p và adjusted < p) hoặc
  (raw < p và adjusted ≥ p) → giữ raw, cột `guardrail = "PASS_THRESHOLD_EXCEPTION"`,
  `record_status = "THRESHOLD_EXCEPTION"`.
- Điểm bị cắt ở 0 hoặc 10 sau khi dịch → `guardrail = "BOUNDARY_CLIPPED"`.
- Điểm 0 → `guardrail = "ZERO_KEPT"` (giữ hành vi cũ).
- Kiểm chứng cho mỗi lớp ADJUSTMENT_PROPOSED, trên SV không thuộc ngoại lệ:
  `order_preserved` (Spearman trước/sau == 1), `max_distance_error = max(d) - min(d)` với
  d = adjusted - raw (phải == 0), `guardrail_exceptions` = số ngoại lệ.
- summary.json thêm: `threshold_exceptions`, `boundary_clipped`, `xai_causes` (đếm main_cause
  của lớp không NORMAL).

**Kiểm tra:** mọi lớp được hiệu chỉnh có max_distance_error == 0; không SV nào đổi trạng thái đạt/trượt.

---
## Phase 5 – API và kiểm thử bán tổng hợp

- API: `GET /api/sections/{id}/explain` trả gap, ability_part, ability_<nhóm>, class_<k>,
  main_cause, recommended_action, xai_explanation, shift_from_<k>. (Tùy chọn: waterfall chart
  trên trang chi tiết lớp.)
- Test mới `tests/test_explain.py`, dựa trên dữ liệu demo, mỗi kịch bản tiêm vào 1 lớp năm ≥ 2022:
  1. +1,5 chỉ vào `exam`, tính lại HP theo trọng số → main_cause == "exam"
  2. +2,0 chỉ vào `continuous`, tính lại HP → main_cause == "continuous"
  3. cộng thẳng +2,0 vào HP, giữ thành phần → main_cause == "off_formula", không ADJUSTMENT_PROPOSED
  4. lớp gồm SV giỏi nhất (điểm sinh từ năng lực thật, không tiêm) → main_cause ∈ {ABILITY, NONE}
  5. các đẳng thức cộng của Phase 1–2 và kiểm tra Phase 4
- Kịch bản 1 (tiêm vào Thi, lớp đủ bằng chứng) PHẢI cho ADJUSTMENT_PROPOSED – đây là test dương duy nhất
  chứng minh hệ thống vẫn hiệu chỉnh được (test_pipeline đã bỏ `proposed_sections >= 1`).
- Tạo kịch bản tiêm ngay trong test (không phụ thuộc make_demo).
- **Hiệu năng:** `explain_predictions` dùng lại mô hình đã huấn luyện trong `out_of_time_predictions`
  (trả kèm dict {năm: mô hình} hoặc cache trong bộ nhớ) thay vì huấn luyện lại; kết quả SHAP phải giữ
  nguyên. Đo thời gian pipeline trên dữ liệu thật trước/sau, báo 1 dòng; khôi phục thời gian chờ test_api.
- **Demo trình bày (sau khi test đạt):** sửa `sample/make_demo.py` để lạm phát được tiêm qua thành phần
  (vd +2,0 vào Thi rồi tính lại HP theo trọng số; 1 lớp +2,0 vào KTTX; giữ 1 lớp cộng thẳng HP để minh họa
  off_formula; giữ lớp nén phân phối). Cập nhật `demo_truth.json` và test liên quan.

