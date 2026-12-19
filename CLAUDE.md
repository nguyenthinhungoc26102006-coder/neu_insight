# NEU Insight – ghi chú cho Claude Code

Dự án FIT Innovation 2026 (nhóm 5G). FastAPI + pipeline phân tích điểm học phần.
Luồng: `engine` (làm sạch, đặc trưng lịch sử) → `modeling` (Ridge/CatBoost ngoài thời gian)
→ `detection` (nhóm tham chiếu, 4 tín hiệu, nhãn) → `remediation` (Empirical Bayes, conformal)
→ `tci` (TCI thang 4) → `main.py` (API). Điều phối ở `app/pipeline.py`, mọi ngưỡng ở `app/config.py`.

## Quy tắc làm việc
- Việc đang làm: triển khai theo `docs/SPEC_XAI.md`, **mỗi phiên chỉ làm một Phase**.
- Không đọc file báo cáo .docx; spec đã chứa đủ yêu cầu.
- Không đổi hành vi hiện có ngoài phạm vi spec (công thức δ, Z, tín hiệu, nhãn, TCI giữ nguyên).
- Không ghi đè điểm gốc; điểm 0 và điểm thiếu không bao giờ bị hiệu chỉnh.
- Ngưỡng mới phải khai báo trong `config.py`, không hard-code.
- Sau mỗi Phase: chạy `python -m pytest tests -q` và chạy demo (`sample/make_demo.py`) để kiểm tra.
- Tên cột kết quả dùng tiếng Anh; câu giải thích cho người dùng viết tiếng Việt.

## Dữ liệu
- Thang 10 cho dự báo/phát hiện/hiệu chỉnh; thang 4 chỉ trong TCI.
- Cột trọng số mỗi lớp: `Cơ cấu trọng số suy ra (CC/KTTX/Thi, %)`, dạng "10/20/70". Cơ cấu
  đổi theo năm (các năm đầu 10/20/70, các năm sau 10/40/50). Luôn lấy trọng số từ cột này,
  không tự ước lượng; chỉ so sánh các lớp cùng cơ cấu.
- Phase 0, Phase 1 và Phase 1b đã xong; tiếp theo là Phase 2.
- Cột trọng số là trọng số **suy ra** của BTC (không chính thức), trống ở 355/877 lớp; xử lý theo Phase 1b.
- Đạt học phần: HP ≥ 4,5. Điểm 0 gồm cả vắng thi/bỏ học. Chỉ là điểm lần 1.
- Đồ án/thực tập/khóa luận chấm theo từng SV, thường chỉ có Thi và HP: luôn tách riêng khi so sánh.
- KTTX do giảng viên tự chấm; Thi do hai giảng viên chấm; dữ liệu không có hình thức thi.
- 2019-2020: phần lớn dòng chỉ có Thi và HP. Một số lớp 2025-2026 chưa có Thi/HP. Học kỳ 3 rất ít.
- Khóa SV trống ~0,1% dòng. K61 = nhập học 2019 (entry_year = 1958 + số khóa, đã kiểm chứng K61–K67).
- Điều kiện sử dụng dữ liệu của BTC: chỉ phân tích tổng hợp, không định danh SV/giảng viên.
- Thành phần điểm trong DataFrame: `attendance` (CC), `continuous` (KTTX), `exam` (Thi), `score` (HP).
- Dữ liệu chỉ từ 2019–2020; năm đầu không có dự báo (`NOT_AVAILABLE`).
