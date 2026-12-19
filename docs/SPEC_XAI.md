SPEC – Bổ sung XAI và rào an toàn (theo báo cáo mục 2.6, 3.2, 3.4, 5.1b)

Làm lần lượt Phase 0 → 5. Mỗi Phase phải qua kiểm tra của nó trước khi sang Phase sau. Ký hiệu: s = lớp, g = nhóm tham chiếu của s (lấy từ detection.ReferenceIndex(sections).peers(row), đã loại chính lớp s). Mọi số là thang 10.

Phase 0 – Sinh viên chưa có lịch sử điểm (đã duyệt; làm TRƯỚC Phase 1)

Vấn đề hiện tại: Ridge điền 0 cho đặc trưng lịch sử bị khuyết rồi mới chuẩn hóa → méo thống kê chuẩn hóa và hạ điểm kỳ vọng của SV chưa có lịch sử (~0,4 điểm trên dữ liệu demo).

Bước 0 – Đo hiện trạng (ghi ra reports/, chưa sửa): trên dữ liệu thật và demo, đếm số dòng/tỷ lệ prior_count == 0 theo năm học và theo khóa; MAE và trung bình phần dư (bias) theo năm, tách nhóm có/không có lịch sử. Lưu kết quả để so sánh sau khi sửa.

Trạng thái lịch sử mỗi dòng (engine.py, cột history_status):
Năm vào trường: parse số khóa từ cohort ("K61" → 61), entry_year = 1958 + số khóa (khai báo cohort_entry_offset = 1958 trong config). Kiểm chứng trên dữ liệu: với các khóa ≥ K61, năm học sớm nhất xuất hiện phải bằng entry_year; nếu lệch thì báo lại, không tự đoán.
HAS_HISTORY: prior_count > 0.
NEW_STUDENT: prior_count == 0 và year_start == entry_year (tân SV thật).
CENSORED_HISTORY: prior_count == 0 và (year_start > entry_year hoặc entry_year < năm đầu dữ liệu), tức SV đã học trước đó nhưng lịch sử nằm ngoài dữ liệu. Không parse được khóa → CENSORED_HISTORY.
Thêm cờ history_truncated = entry_year < năm đầu dữ liệu (lịch sử có nhưng bị cắt một phần).
Mô hình (modeling.py):
Ridge: thay SimpleImputer(fill_value=0) bằng SimpleImputer(strategy="median", add_indicator=True).
Thêm 2 đặc trưng số 0/1 cho cả Ridge và CatBoost: is_new_student, is_censored_history.
CatBoost giữ NaN như cũ.
Điều kiện cấp lớp (detection.py/remediation.py): tính censored_fraction của lớp. Nếu censored_fraction > 0.5 (config max_censored_fraction_for_adjustment) → không được ADJUSTMENT_PROPOSED, chỉ REVIEW_REQUIRED với ghi chú "Hơn nửa lớp thiếu lịch sử điểm trong dữ liệu". Lớp toàn tân SV (NEW_STUDENT) KHÔNG bị chặn, vì nhóm tham chiếu cùng môn cùng kỳ cũng là tân SV.
Khoảng conformal theo nhóm (remediation.py): bán kính tính riêng theo (nhóm môn × has_history), lùi về (has_history) rồi toàn cục khi nhóm có < 100 bản ghi hiệu chuẩn; ghi pi_group để biết dùng bán kính nào.
Giải thích: history_status của lớp được tóm tắt vào summary và anomalies.csv (new_student_fraction, censored_fraction); Phase 1 xếp cột chỉ báo thiếu vào nhóm SHAP experience.
Benchmark: chạy lại Bước 0 sau khi sửa, ghi bảng trước/sau (MAE theo năm, MAE và bias theo history_status) vào BENCHMARK_AND_VALIDATION.md.

Kiểm tra: test hiện có vẫn đạt; trên demo, MAE mỗi năm 2020–2024 không tăng (tham chiếu đo trước: 1,43 / 1,01 / 1,06 / 1,01 / 1,01); |bias| của nhóm không có lịch sử giảm so với trước; lớp có censored_fraction > 0,5 không bao giờ ADJUSTMENT_PROPOSED.

Phase 1 – SHAP cho điểm kỳ vọng (file mới app/explain.py)

Hàm explain_predictions(df) -> df thêm cột cho các dòng có expected:

Với mỗi năm Y có dự báo: dựng lại đúng mô hình đã chọn (model_name), cùng dữ liệu train (năm < Y), cùng tham số như modeling.py (tái dùng _ridge(), _feature_table(), CAT, NUM).
Ridge – SHAP chính xác: biến đổi X bằng bước tiền xử lý của pipeline, mu = trung bình trên tập train, phi = (Xt - mu) * coef; cộng các cột one-hot về biến gốc (tên cat__<biến>_...).
CatBoost: model.get_feature_importance(Pool(X, cat_features=CAT), type="ShapValues").
Cộng SHAP theo nhóm và ghi cột shap_<nhóm>:
ability: prior_mean, prior_std, prior_group_mean
(nhóm assessment đã bỏ – xem Phase 1b mục 3)
experience: prior_count, prior_group_count, prior_credits, is_new_student, is_censored_history, và các cột chỉ báo thiếu (num__missingindicator_*) của Phase 0
course: course, group, credits, ep, project
cohort: cohort, faculty
time: year_start, semester
shap_baseline = expected - tổng SHAP (gồm intercept và phần cắt [0,10]) để tổng luôn khớp.

Kiểm tra: với mọi dòng, shap_baseline + sum(shap_*) == expected (sai số < 1e-6).

Phase 1b – Cơ cấu trọng số khác nhau giữa các năm (làm sau Phase 1, trước Phase 2)

Bối cảnh: các năm đầu dùng 10/20/70, các năm sau dùng 10/40/50. Trọng số chỉ lấy từ cột Cơ cấu trọng số suy ra (CC/KTTX/Thi, %) của file tải lên, không tự ước lượng.

Trọng số cấp lớp (engine.py): parse cột trọng số (chuẩn hóa tổng = 1) → w_attendance, w_continuous, w_exam cho mỗi dòng và weight_scheme dạng chuỗi chuẩn hóa ("10/40/50").
Mỗi lớp phải có đúng 1 scheme; nhiều scheme trong một lớp → lớp bị DATA_QUALITY_REVIEW (ghi lý do "nhiều cơ cấu trọng số trong cùng lớp").
Bối cảnh dữ liệu (đã kiểm tra): cột này do BTC suy ngược từ điểm, không phải trọng số chính thức; để trống khi < 80% dòng khớp. 355/877 lớp trống (cả lớp, không có lớp trống một phần, không lớp nào có 2 scheme). 11 scheme khác nhau; chuyển 10/20/70 → 10/40/50 từ HK2 2021-22. Lớp có khai báo khớp công thức rất tốt (0,3% dòng lệch > 0,15).
Lớp thiếu trọng số – chỉ chọn trong các scheme BTC đã dùng, không ước lượng tự do (không NNLS). Config weight_inference = "verified" (mặc định) hoặc "declared_only" (chỉ bỏ bước 2 và 3; bước 1 vẫn chạy vì đó là dữ liệu BTC khai báo ở lớp cùng môn cùng kỳ). 0. (Bỏ qua – đã đo, số liệu ở mục Bối cảnh ở trên.)
Cùng môn + cùng năm học + cùng học kỳ có đúng 1 scheme khai báo → COURSE_TERM_FILLED (chỉ nhận nếu kiểm tra khớp ở bước 3 cũng đạt). KHÔNG lấy từ năm học khác.
Lớp một đầu điểm: chỉ có Thi (hoặc chỉ có CC) và HP = thành phần đó (|lệch| ≤ 0,05) ở ≥ 95% dòng có HP → scheme 0/0/100 (hoặc 100/0/0), weight_source = SINGLE_SCORE. (Dữ liệu: 114 lớp chỉ Thi khớp 98,4% dòng; 54 lớp chỉ CC khớp 99,7%, gần như toàn đồ án.)
Lớp đủ 3 thành phần: thử các scheme đã khai báo ở lớp khác cùng năm học; chọn scheme có tỷ lệ dòng |HP − Σw·comp| > 0,15 nhỏ nhất (thành phần trống tính là 0); chấp nhận nếu tỷ lệ đó ≤ 5% (ngưỡng hiệu chuẩn: 516/522 lớp khai báo đạt) → VERIFIED_MATCH. (Dữ liệu: ~132 lớp đạt.)
Còn lại → MISSING. Lớp có ô khai báo → DECLARED.
Ghi weight_match_rate của mọi lớp (kể cả DECLARED) để minh bạch.
Đồ án/thực tập/khóa luận (cột "Là đồ án…" = Có): điểm do GVHD chấm theo từng SV, thường chỉ có Thi và HP. Không tách theo thành phần, không bao giờ ADJUSTMENT_PROPOSED (chỉ REVIEW_REQUIRED), nhóm tham chiếu chỉ gồm lớp đồ án (giữ nguyên ràng buộc cờ đồ án ở mọi tầng).
Lớp MISSING: nhóm tham chiếu chỉ dùng tầng 1 (cùng môn, cùng năm, cùng kỳ) và tầng 3 (cùng nhóm môn, cùng năm); không được ADJUSTMENT_PROPOSED (REVIEW_REQUIRED, ghi chú "thiếu cơ cấu trọng số"). Lớp có > 50% dòng có điểm mà thiếu trọng số → DATA_QUALITY_REVIEW.
Ghi reports/weight_audit.csv (mỗi lớp: năm, kỳ, môn, đồ án, weight_scheme, weight_source, weight_match_rate). Trong chat chỉ tóm tắt số lớp theo weight_source, KHÔNG in bảng.
Nhóm tham chiếu cùng cơ cấu (detection.ReferenceIndex): ở cả 4 tầng chỉ lấy lớp có cùng weight_scheme. Nếu không tầng nào đủ ≥ 2 lớp cùng scheme → chạy lại 4 tầng không ràng buộc scheme và gắn peer_scheme_mixed = True. Lớp thiếu scheme được ghép như cũ (không ràng buộc).
[ĐÃ QUYẾT – không dùng] Đưa w_* vào đặc trưng mô hình: đã thử, MAE trên dữ liệu thật xấu đi ở 5/6 năm (vd 2020: 1,61 → 1,75; 2022: 1,235 → 1,285) và bias tân SV tăng (+0,85 → +0,95). Lý do: cơ cấu đổi theo thời gian nên mô hình học-từ-quá-khứ gặp cơ cấu hiếm. → Bỏ w_* khỏi đặc trưng và bỏ nhóm SHAP assessment; w_* chỉ dùng cho nhóm tham chiếu (bước 2) và phân rã Phase 2. Ghi kết quả thử nghiệm âm này vào BENCHMARK_AND_VALIDATION.md.
Cô lập test: pytest không được ghi vào output/ hay reports/ thật – dùng thư mục tạm (tmp_path/biến môi trường cho thư mục output).
Benchmark bias theo năm × (NEW_STUDENT / HAS_HISTORY / CENSORED_HISTORY), mô hình được chọn, ghi reports/bias_by_year.csv; chat chỉ in bảng tổng hợp ≤ 25 dòng (năm × nhóm: n, MAE, bias).

Kiểm tra: test cũ đạt; đẳng thức SHAP của Phase 1 vẫn đúng (sau khi bỏ assessment); với lớp không có peer_scheme_mixed, mọi lớp tham chiếu cùng weight_scheme; báo số lớp bị peer_scheme_mixed (1 dòng). Hiển thị cho người dùng: thêm weight_scheme, weight_source, weight_match_rate vào anomalies.csv, summary.json (đếm theo weight_source) và trang chi tiết lớp (1 dòng chữ).

Phase 1c – Hiệu chỉnh độ lệch theo (năm × nhóm lịch sử) (làm đầu phiên Phase 2)

Bối cảnh (dữ liệu thật, bias = điểm thực − kỳ vọng): tân SV bị dự báo thấp hơn nhóm có lịch sử cùng năm: 2020 +1,21; 2021 +2,46; 2022 +1,81; 2023 +0,37; 2024 +0,14; 2025 −0,05. Nguyên nhân: mô hình học-từ-quá-khứ có quá ít tân SV các năm trước. Làm méo phần E/C ở Phase 2 và khoảng 95%.

Sau out_of_time_predictions, với mỗi dòng có dự báo: nhóm h = history_status (NEW_STUDENT / HAS_HISTORY / CENSORED_HISTORY), năm Y. offset(Y, h, s) = trung bình phần dư của các dòng cùng (Y, h) thuộc lớp khác s (leave-one-class-out). Chỉ áp dụng khi số dòng dùng để tính ≥ 100 (config bias_offset_min_rows); không đủ → offset = 0. Giới hạn |offset| ≤ 3.
expected_raw = dự báo gốc của mô hình (giữ lại); expected = clip(expected_raw + offset, 0, 10); residual = score − expected. Mọi bước sau (δ, EB, conformal, Phase 2) dùng expected mới.
SHAP: thêm nhóm calibration = offset (nhãn "Hiệu chỉnh theo năm và nhóm SV"); shap_baseline tính lại để shap_baseline + Σ shap_* == expected vẫn đúng.
Ghi reports/bias_by_year.csv trước/sau (n, MAE, bias theo năm × nhóm), chat chỉ in bảng tổng hợp có cột n. Ghi tóm tắt vào BENCHMARK_AND_VALIDATION.md.

Kiểm tra: sau hiệu chỉnh, |bias| mỗi ô (năm × nhóm, n ≥ 100) ≤ 0,15; MAE tân SV 2021–2022 giảm; đẳng thức SHAP đúng; test hiện có đạt; một lớp tiêm +2,0 trong test không tự kéo offset của chính nó (nhờ leave-one-class-out).

Phase 2 – Phân rã chênh lệch cấp lớp (app/explain.py)
Mô hình thành phần: với mỗi k ∈ {attendance, continuous, exam}, huấn luyện Ridge ngoài thời gian giống hệt mô hình điểm HP (cần ≥ 200 dòng train) → cột exp_<k>; phần dư comp - exp_<k>.
Trọng số lớp: dùng w_* từ Phase 1b (chỉ DECLARED). Lớp weight_source = MISSING → chỉ tách gap = ability_part + class_part, không tách theo thành phần, câu giải thích ghi rõ "thiếu cơ cấu trọng số". Không dùng NNLS.
Phân rã (chỉ dùng dòng có score và expected; mốc tham chiếu = trung bình các chỉ số cấp lớp của các lớp tham chiếu, dùng trung bình để các phần cộng đúng):
gap = mean(score)_s - mean(score)_g
ability_part = mean(expected)_s - mean(expected)_g ; class_part = gap - ability_part
ability_<nhóm> = mean(shap_<nhóm>)_s - mean(shap_<nhóm>)_g (cả baseline)
class_<k> = w_k,s * (mean resid_k,s - mean resid_k,g)
Khoản cơ cấu (chỉ khác 0 khi peer_scheme_mixed): class_structure = sum_k (w_k,s - mean w_k,g) * mean comp_k,g (mean comp_k,g = điểm thành phần thô TB của nhóm tham chiếu); nhãn "Khác cơ cấu trọng số".
class_off_formula = class_part - sum(class_<k>) - class_structure
Kiểm tra dòng: |score − Σ w_k·comp_k| > 0,15 (làm tròn) → đếm n_formula_mismatch của lớp.
Nếu lớp không có dự báo (≥ 8 dòng) hoặc < 2 lớp tham chiếu có dự báo → chế độ RAW_COMPONENTS_ONLY: gap theo điểm thô, ability_part = NaN, class_<k> = w_k,s * (mean comp_k,s - mean comp_k,g), phần còn lại vào off_formula.
explain_status = MODEL_DECOMPOSITION / RAW_COMPONENTS_ONLY / NO_REFERENCE.
Nguyên nhân chính main_cause (ngưỡng mới trong config: explain_min_gap = 0.25):
|gap| < 0.25 → NONE
|class_part| < 0.25 hoặc |ability_part| ≥ 2·|class_part| → ABILITY
ngược lại → thành phần có |giá trị| lớn nhất trong {exam, continuous, attendance, structure, off_formula}
structure → hành động REVIEW_ONLY, câu đề xuất "Chênh lệch chủ yếu do khác cơ cấu trọng số so với lớp tham chiếu; không phải lỗi chấm, không hiệu chỉnh".
RAW_COMPONENTS_ONLY và lớp không NORMAL → NO_MODEL (trừ khi lớn nhất là off_formula)
Hành động recommended_action: ABILITY/NONE → NO_ADJUSTMENT; exam, continuous → ADJUST_ALLOWED; attendance, off_formula, NO_MODEL → REVIEW_ONLY. Lớp đồ án hoặc weight_source MISSING → luôn REVIEW_ONLY. Câu đề xuất dùng đặc điểm chấm của BTC: KTTX do giảng viên tự chấm → "rà soát tiêu chí chấm quá trình của giảng viên"; Thi do hai giảng viên chấm, dữ liệu không ghi hình thức thi → "rà soát đề thi/hình thức thi và đáp án".
Câu giải thích xai_explanation (tiếng Việt, sinh từ số), mẫu: "Lớp lệch +1,40 điểm so với TB nhóm tham chiếu. Trong đó +0,30 do bản thân SV và +1,10 do lớp. Yếu tố SV lớn nhất: Năng lực nền +0,25. Phần do lớp: Thi +0,85; KTTX +0,20; CC +0,03; ngoài công thức +0,02. Lệch chủ yếu ở điểm THI. Đề xuất: rà soát đề thi, đáp án, chấm thi."

Kiểm tra: ability_part + class_part == gap; sum(ability_<nhóm>) == ability_part; sum(class_<k>) + class_structure + class_off_formula == class_part (sai số < 1e-6). Test thêm: một lớp 10/40/50 so với nhóm toàn 10/20/70 (ép peer_scheme_mixed), không tiêm lệch → main_cause ∈ {structure, ABILITY, NONE}, không phải off_formula.

Phase 3 – Hiệu chỉnh theo nguyên nhân (app/remediation.py)
Thứ tự trong pipeline.py: predictions → detect_sections → explain → adjust_grades → tci.
Thêm điều kiện thứ 5 cho ADJUSTMENT_PROPOSED: recommended_action == "ADJUST_ALLOWED". Nếu lớp đủ 4 điều kiện cũ nhưng không đạt điều kiện này → REVIEW_REQUIRED, ghi chú "Nguyên nhân chính không phải thành phần chấm điểm hợp lệ: chỉ rà soát".
Phân bổ mức dịch: shift_from_<k> = applied_shift * class_<k> / class_part (k gồm off_formula); tổng = applied_shift.
Đưa main_cause, recommended_action, xai_explanation, các cột phân rã vào anomalies.csv.

Kiểm tra: lớp có main_cause ∉ {exam, continuous} không bao giờ ADJUSTMENT_PROPOSED.

Phase 4 – Rào an toàn và kiểm chứng bảo toàn (app/remediation.py, config.py)
pass_threshold = 4.5 trong config (theo mô tả dữ liệu của BTC: đạt học phần khi từ 4,5; ≥ 4,0 chỉ giữ để so với cách tính cũ).
Không tự vượt ngưỡng đạt theo cả hai chiều: nếu (raw ≥ p và adjusted < p) hoặc (raw < p và adjusted ≥ p) → giữ raw, cột guardrail = "PASS_THRESHOLD_EXCEPTION", record_status = "THRESHOLD_EXCEPTION".
Điểm bị cắt ở 0 hoặc 10 sau khi dịch → guardrail = "BOUNDARY_CLIPPED".
Điểm 0 → guardrail = "ZERO_KEPT" (giữ hành vi cũ).
Kiểm chứng cho mỗi lớp ADJUSTMENT_PROPOSED, trên SV không thuộc ngoại lệ: order_preserved (Spearman trước/sau == 1), max_distance_error = max(d) - min(d) với d = adjusted - raw (phải == 0), guardrail_exceptions = số ngoại lệ.
summary.json thêm: threshold_exceptions, boundary_clipped, xai_causes (đếm main_cause của lớp không NORMAL).

Kiểm tra: mọi lớp được hiệu chỉnh có max_distance_error == 0; không SV nào đổi trạng thái đạt/trượt.

Phase 5 – API và kiểm thử bán tổng hợp
API: GET /api/sections/{id}/explain trả gap, ability_part, ability_<nhóm>, class_<k>, main_cause, recommended_action, xai_explanation, shift_from_<k>. (Tùy chọn: waterfall chart trên trang chi tiết lớp.)
Test mới tests/test_explain.py, dựa trên dữ liệu demo, mỗi kịch bản tiêm vào 1 lớp năm ≥ 2022:
+1,5 chỉ vào exam, tính lại HP theo trọng số → main_cause == "exam"
+2,0 chỉ vào continuous, tính lại HP → main_cause == "continuous"
cộng thẳng +2,0 vào HP, giữ thành phần → main_cause == "off_formula", không ADJUSTMENT_PROPOSED
lớp gồm SV giỏi nhất (điểm sinh từ năng lực thật, không tiêm) → main_cause ∈ {ABILITY, NONE}
các đẳng thức cộng của Phase 1–2 và kiểm tra Phase 4
Không sửa sample/make_demo.py (giữ dữ liệu demo cũ); tạo kịch bản tiêm ngay trong test.