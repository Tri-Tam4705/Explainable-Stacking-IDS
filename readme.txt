DỰ ÁN CÔNG NGHỆ THÔNG TIN

Đề tài: Ứng dụng học máy để phát hiện xâm nhập mạng dựa trên mô hình Stacking Ensemble có giải thích
Tên tiếng Anh: Application of Machine Learning for Network Intrusion Detection Based on Explainable Stacking Ensemble
Sinh viên thực hiện: Phan Trí Tâm (52300253), Nguyễn Tiến Phú (52300239)
Giảng viên hướng dẫn: TS. Trương Đình Tú
Khoa Công nghệ Thông tin, Trường Đại học Tôn Đức Thắng, 2026
Mã nguồn trên GitHub: https://github.com/Tri-Tam4705/Explainable-Stacking-IDS


1. NỘI DUNG THƯ MỤC

source_code\
  readme.txt                  Tài liệu này.
  Source\                     Mã nguồn dự án (đã bỏ .venv, __pycache__, .pytest_cache, .git và nhật ký chạy).
    main.py                   Điểm vào: python main.py <lệnh>.
    src\xsids\                Thư viện của dự án: dữ liệu, đặc trưng, mô hình, giải thích, báo cáo.
    scripts\                  Các bước chạy, đánh số 00 đến 29.
    tests\                    116 kiểm thử tự động (pytest).
    configs\                  Cấu hình dữ liệu, làm sạch, chia tập, mô hình và giải thích.
    docs\STEPS.md             Mô tả chi tiết từng bước.
    data\raw\                 Hai bộ dữ liệu ở dạng nén .csv.gz (NF-UNSW-NB15-v2 khoảng 35 MB,
                              NF-CSE-CIC-IDS2018-v2 khoảng 641 MB). Chương trình đọc trực tiếp, không cần giải nén.
    models\unsw, models\cse   Mô hình chính đã huấn luyện (seed 42): bốn mô hình thành phần và meta-learner.
    reports\                  Kết quả của lần chạy dùng trong báo cáo (JSON, Markdown, summary.txt, hình).
    ket_qua_tham_khao\        Bản sao của reports\ để đối chiếu khi chạy lại.
    requirements.txt          Thư viện cần cài (phiên bản tối thiểu).
    requirements-lock.txt     Đúng phiên bản thư viện đã dùng để ra số liệu trong báo cáo.
    README.md, HUONG_DAN_CHAY.md   Mô tả dự án và hướng dẫn chạy đầy đủ.

Dự án viết bằng Python, không có thư mục node_modules, bin, obj hay build. Thư viện được cài bằng pip theo
requirements.txt, nên gói nộp không kèm thư viện.


2. YÊU CẦU

- Windows 10 hoặc 11 (đã chạy trên Windows 11), Python 3.12 (đã dùng 3.12.2).
- RAM khoảng 12 GB khi chuẩn bị bộ CSE (18,9 triệu luồng). Máy 32 GB chạy được toàn bộ quy trình.
- Ổ đĩa trống khoảng 3 GB cho dữ liệu đã xử lý và mô hình sinh ra khi chạy.


3. CÀI ĐẶT

Mở PowerShell tại thư mục Source (thư mục có file main.py), chạy:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements-lock.txt

Nếu PowerShell chặn script, chạy "Set-ExecutionPolicy -Scope Process Bypass" rồi bật lại .venv.

Kiểm tra môi trường và chạy kiểm thử:

    python main.py check
    python -m pytest tests

Kết quả mong đợi: mọi dòng của "check" là [OK], pytest báo 116 passed.


4. CHẠY

Chạy toàn bộ quy trình trên cả hai bộ dữ liệu:

    python main.py all

Các bước chính, chạy riêng được từng bước:

    python main.py step1      Đọc dữ liệu, rà soát, làm sạch, gộp luồng trùng lặp, chia train/val/test
    python main.py step2      Chọn 25 đặc trưng chung cho hai bộ dữ liệu
    python main.py models     Huấn luyện bốn mô hình và stacking, tính SHAP gộp
    python main.py eval       Độ ổn định của SHAP gộp và ablation
    python main.py cross      Đánh giá chéo bộ dữ liệu và LOFO
    python main.py shift      Dịch chuyển phân phối giữa hai bộ dữ liệu
    python main.py report     Tổng hợp kết quả vào reports\summary.txt và vẽ biểu đồ (vài giây)

Các thí nghiệm bổ sung (không nằm trong "all"): multiseed, multisplit, diagnose, retrain, trust,
explaincheck, groupshap, attacktype, labelaudit. Cách dùng và thời gian chạy của từng lệnh có trong HUONG_DAN_CHAY.md.

Chạy thử nhanh để kiểm tra quy trình (mô hình nhỏ, ghi đè kết quả hiện có, không dùng cho báo cáo):

    python main.py all --fast --n-bootstrap 3

Thời gian tham khảo (i5-12450H, 32 GB RAM): bước models trên CSE khoảng 4 giờ 20 phút, eval, cross và shift
thêm khoảng 1 giờ. UNSW thì nhanh hơn.


5. XEM KẾT QUẢ

- reports\summary.txt: bảng tổng hợp mọi kết quả, mở bằng Notepad.
- reports\figures\fig_*.png: các biểu đồ dùng trong báo cáo.
- reports\*.json: số liệu chi tiết của từng bước.

Mở summary.txt có sẵn để xem kết quả mà không cần chạy lại. Lệnh "python main.py report" tạo lại bảng và hình
từ các file JSON trong reports\.


6. LƯU Ý

- Giữa các lần chạy, số liệu lệch nhẹ ở chữ số thập phân cuối, một phần vì dự đoán out-of-fold của LightGBM
  chưa tất định khi chạy đa luồng. Các nhận định chính trong báo cáo không đổi.
- Lệnh "models" ghi đè mô hình trong models\unsw và models\cse.
- Không trộn kết quả của hai lần chạy khác nhau trong cùng thư mục reports\.
