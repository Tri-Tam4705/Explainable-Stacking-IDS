# Lộ trình thực hiện và liên hệ với báo cáo

| Bước | Nội dung | Đầu ra | Mục trong báo cáo |
|---|---|---|---|
| 0 | Môi trường, cấu trúc mã nguồn, cấu hình | Repo chạy được, kiểm thử đạt | 3.7 |
| 1 | Nạp, rà soát, làm sạch và chia tập cho hai bộ dữ liệu | Parquet train/val/test, báo cáo rà soát | 3.3, 4.1 |
| 2 | Tạo và chọn đặc trưng: giải mã cờ TCP, tỷ lệ, gộp đặc trưng tương quan, chọn đại diện (chỉ học trên train) | Ma trận đặc trưng, bảng đặc trưng theo nhóm | 3.4 |
| 3 | Bốn mô hình đơn | Bảng hiệu năng | 3.5.1, 4.2 |
| 4 | Stacking out-of-fold với meta-learner tuyến tính | Mô hình stacking, hiệu năng | 3.5.2, 4.2, 4.3 |
| 5 | Gộp TreeSHAP theo trọng số meta-learner, kiểm tra tính cộng | Mô-đun giải thích, kiểm thử số học | 3.6.1, 4.5.1 |
| 6 | Đánh giá lời giải thích: độ ổn định, độ trung thực, so với E1 và E2 | Kết quả cho RQ2 | 3.8.2, 4.5, 4.6 |
| 7 | Điểm đồng thuận A(x) và ablation | Kết quả A(x) và ablation | 3.6.2, 4.5.5, 4.7 |
| 8 | Đánh giá chéo bộ dữ liệu và LOFO | Kết quả cho RQ3 | 3.8.3, 4.8 |
| 9 | Tổng hợp bảng và hình | Bảng tổng hợp, biểu đồ | Chương 4, Chương 5 |

Nguyên tắc: mỗi bước xong thì có kiểm thử, có số liệu ghi vào `reports/`, và báo cáo chỉ dùng số liệu đã chạy thật.


## Trạng thái mã nguồn

Mọi bước dưới đây đã chạy trên toàn bộ hai bộ dữ liệu UNSW và CSE.

| Bước | Script | Lệnh chạy |
|---|---|---|
| 0, 1 | Rà soát, làm sạch, chia tập (`01b`, `02`, `03`) | `main.py step1` |
| 2 | Tạo và chọn đặc trưng (`05`) | `main.py step2` |
| 3 | `scripts/06_baselines.py` | `main.py models` |
| 4 | `scripts/07_stacking.py` | `main.py models` |
| 5 | `scripts/08_explain.py` (gộp SHAP, kiểm tra tính cộng, điểm đồng thuận) | `main.py models` |
| 6 | `scripts/09_stability.py` (độ ổn định thứ hạng toàn cục, kiểm tra tất định, so sánh E1 và E2) | `main.py eval` |
| 7 | `scripts/10_ablation.py` (ablation hiệu năng và ablation A(x), thay bằng trung vị) | `main.py eval` |
| 8 | `scripts/11_cross_lofo.py` (đánh giá chéo bộ dữ liệu và LOFO) | `main.py cross` |
| 8b | `scripts/16_shift.py` (dịch chuyển phân phối, chọn lại ngưỡng) | `main.py shift` |
| 9 | `scripts/13_summary.py` (bảng tổng hợp và biểu đồ, đọc từ `reports/`) | `main.py report` |
| Tùy chọn | `scripts/17_multiseed.py` (nhiều seed) | `main.py multiseed` |
| Tùy chọn | `scripts/18_diagnostics.py` (trọng số meta-learner và tấn công bị bỏ sót) | `main.py diagnose` |

## Bước 6: độ ổn định của SHAP gộp

TreeSHAP tất định: cùng mô hình và cùng luồng thì luôn cho cùng φ. Vì vậy `09_stability.py` đo hai đại lượng khác nhau.

| Độ đo | Cách tính | Ý nghĩa |
|---|---|---|
| Kiểm tra tính lại | Tính lại SHAP gộp trên đúng các luồng của bước 5, so thứ hạng nhóm từng luồng với bản đã lưu (Kendall τ) | Phải bằng 1. Khác 1 nghĩa là mô hình hoặc mẫu đã đổi sau bước 08 |
| Ổn định thứ hạng toàn cục | Bootstrap tập luồng (mặc định 200 lần), so thứ hạng trung bình \|φ\| của 6 nhóm và của 25 đặc trưng với toàn bộ mẫu, thêm Jaccard của 5 đặc trưng đứng đầu | Nhận định "nhóm hay đặc trưng nào quan trọng nhất" có phụ thuộc vào tập luồng được chọn hay không |

Bản trước của script so thứ hạng của luồng i với luồng thứ i của mẫu bootstrap, tức một luồng khác chọn ngẫu nhiên. Các giá trị τ khoảng 0,67 (UNSW)
và 0,70 (CSE) của bản đó đo mức giống nhau giữa hai luồng bất kỳ chứ không đo độ ổn định, nên không được dùng trong báo cáo.
Bản đó cũng tính lại SHAP 20 lần nên bước `eval` mất nhiều giờ, còn bản mới chỉ tính một lần.


## Chạy toàn bộ hệ thống

`python main.py all` gọi lần lượt `check`, `step1`, `step2`, `models`, `eval`, `cross`, `shift`, `report`. Cờ `--from <bước>` cho phép
chạy tiếp từ giữa chừng. Các cờ `--fast`, `--datasets`, `--n-explain`, `--n-bootstrap`, `--fill` và các cờ khác được chuyển cho từng bước.
Thời gian tham khảo trên một máy Windows (i5-12450H, 32 GB RAM) với toàn bộ hai bộ dữ liệu: bước `models` của CSE mất khoảng 4 giờ 20 phút, các bước `eval`, `cross`, `shift` của CSE thêm khoảng 1 giờ, còn UNSW nhanh hơn nhiều.
Kết quả UNSW có thể khác nhau giữa hai lần huấn luyện lại (CSE trùng khớp). Nếu cần số liệu cố định, giữ nguyên `models/` và chỉ chạy `eval`, `cross`.

## Bước 9: tổng hợp và biểu đồ

`python main.py report` đọc các file trong `reports/` (và `data/processed/` cho một số hình), in bảng so sánh,
ghi `reports/summary.txt` và vẽ `reports/figures/fig_*.png`. Phần in của các bước 3 đến 8 dùng cùng bộ định dạng
(`src/xsids/report/`), nên bảng in ở từng bước giống bảng trong bản tổng hợp.

Cách đọc nhanh:
- Bảng mô hình: dấu ★ đánh dấu giá trị tốt nhất của mỗi cột. Vì các mô hình chênh nhau rất ít, nên đọc kèm cột chênh lệch giữa giá trị lớn nhất và nhỏ nhất trên hình.
- Ablation và LOFO: cắt một đặc trưng nghĩa là thay cột đó bằng trung vị của tập val (mặc định, còn `--fill zero` thay bằng 0 như bản cũ) rồi chọn lại ngưỡng trên val, không huấn luyện lại. Đây là độ nhạy của mô hình đã huấn luyện, không phải giá trị của đặc trưng nếu huấn luyện lại không có nó.

## Các script bổ sung (16 đến 27) và thay đổi ở bước 08, 10, 11

| Việc | Script hoặc thay đổi | Ghi chú |
|---|---|---|
| Các bước kiểm tra dùng đúng cùng luồng | `08_explain.py` lưu cột `test_idx`, bước 22 và 24 lấy cùng mẫu con 300 luồng bằng `xsids.explain.common.explain_subsample` (271 luồng UNSW, 253 luồng CSE) | Sửa lệch 29.262 so với 29.261 luồng trên CSE |
| Ablation, LOFO | `10_ablation.py`, `11_cross_lofo.py` có `--fill median` (mặc định) hoặc `zero` | Trung vị của val thay cho 0 để giảm lệch phân phối. Kết quả cũ (thay bằng 0) vẫn tái hiện được bằng `--fill zero` |
| Dịch chuyển phân phối | `scripts/16_shift.py` | KS, PSI của từng đặc trưng, ROC-AUC chéo bộ, DR và FAR sau khi chọn lại ngưỡng trên val của bộ đích |
| Nhiều seed | `scripts/17_multiseed.py --dataset <ds> --seeds 1 2 3 4 5 6 7` | Cả hai bộ, toàn bộ dữ liệu. Tính trung bình ± độ lệch chuẩn và chênh lệch ghép cặp giữa stacking và từng mô hình đơn, không ghi đè mô hình chính |
| Ngưỡng ổn định khi điểm số trùng nhau | `best_threshold` trong `src/xsids/models/evaluate.py` | Trả về điểm giữa của điểm số tốt nhất và điểm số liền dưới. Dự đoán trên val không đổi, nhưng luồng test có điểm đúng bằng ngưỡng không còn đổi nhãn khi điểm lệch 1 đơn vị ở chữ số cuối |
| Chẩn đoán | `scripts/18_diagnostics.py --dataset unsw` (`main.py diagnose`) | Phần A: tương quan, VIF, trọng số khi bỏ từng mô hình, meta-learner không âm, bootstrap trọng số. Phần B: tấn công bị bỏ sót theo loại, có bị cả bốn mô hình bỏ sót không, có thuộc nhóm xung đột nhãn không. Không ghi đè mô hình hay kết quả chính |
| Ablation có huấn luyện lại | `scripts/19_retrain_ablation.py --dataset unsw` (`main.py retrain`) | Bỏ từng nhóm, bỏ riêng `server_psh`, và bỏ bộ ba `server_psh` cùng hai đặc trưng tốc độ, huấn luyện lại cả hệ rồi đánh giá trên test cùng bộ và test của bộ kia. Phép này đo giá trị của đặc trưng, khác bước 7 vốn đo độ nhạy của mô hình đã huấn luyện |
| Nhiều phép chia | `scripts/20_multisplit.py --dataset unsw` (`main.py multisplit`, mặc định 10 phép chia) | Gộp train, val, test rồi chia lại 70/10/20 với seed chia khác nhau. Tính trung bình ± độ lệch chuẩn, kiểm định t ghép cặp, t đã hiệu chỉnh Nadeau-Bengio (vì tập train của các lần chồng nhau) và Wilcoxon cho chênh lệch giữa stacking và từng mô hình đơn. Tập 25 đặc trưng giữ nguyên, không chọn lại cho từng phép chia |
| Kiểm tra lời giải thích | `scripts/22_explain_checks.py`, `23_sanity_randomization.py` (`main.py explaincheck`) | SHAP path-dependent so với interventional (rút 500 luồng lành tính của train, dùng 100 luồng làm tập nền), phép xóa trong phân phối (theo đặc trưng và theo trọn nhóm, trên cả toàn mẫu giải thích của bước 08), khả năng chịu nhiễu, ổn định qua 8 seed (cần `models/<ds>_seed<k>/`), kiểm tra tính hợp lý bằng nhãn xáo trộn, thứ hạng nhóm có trọng số theo dòng cảnh báo |
| Shapley nhóm trong phân phối | `scripts/24_group_shapley.py --dataset unsw` (`main.py groupshap`) | Đủ 2^6 tổ hợp nhóm, láng giềng lành tính của train (tập tham chiếu và tập đánh giá rời nhau). Gồm phép xóa g nhóm so với oracle và kỳ vọng ngẫu nhiên, tương quan trung thực, kiểm tra chéo bằng kernel Shapley, và KernelSHAP mức đặc trưng so với SHAP gộp interventional |
| Gọi tên loại tấn công | `scripts/26_attack_type.py --dataset cse` (`main.py attacktype`) | LightGBM đa lớp trên vector tấn công của train. Lưới tốc độ học 0,05, số lá 31 hoặc 63, trọng số lớp chọn theo macro-F1 trên val (tốc độ học 0,1 làm mô hình đa lớp phân kỳ). Báo cáo precision, recall, F1 có trọng số, mức trần do vector trùng nhiều tên, tỷ lệ đúng qua cả hai bước và TreeSHAP đa lớp |
| Rà soát nhãn | `scripts/27_label_audit.py --dataset cse --retrain` (`main.py labelaudit`) | Luồng trùng 25 đặc trưng với luồng mang nhãn khác, confident learning (Northcutt và cộng sự, 2021) trên xác suất OOF 5 fold của LightGBM, chỉ số khi bỏ vector test nghi sai nhãn và khi huấn luyện lại không có chúng |
| A(x) và tấn công bỏ sót | `scripts/21_trust_missed.py --dataset unsw` (`main.py trust`) | Lấy mẫu cảnh báo sai, cảnh báo đúng và tấn công bỏ sót trên test. Tính ROC-AUC của A(x) khi tách cảnh báo sai (so với z, và trong từng khoảng của z), và SHAP gộp theo nhóm của tấn công bỏ sót so với tấn công bị bắt |
