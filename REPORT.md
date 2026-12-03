# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** yolo26n.pt
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30; car 71, truck 13, pedestrian 5
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `tools/al.py init --seed 42`; danh sách hiện tại khớp đúng với kết quả thuật toán. Công cụ chọn luân phiên giữa các đoạn ghi và bỏ qua ảnh cách ảnh đã chọn dưới 3 giây trong cùng đoạn. Mẫu gồm 3 ảnh mỗi đoạn R01, R02, R03, R07, R08, R09 và 2 ảnh R10, giúp phân bố mẫu trên cả 7 đoạn pool và hạn chế chọn các khung hình quá gần nhau.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Không có

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.796 | 0.765 | 0.843 | 0.802 | 0.892 | 0.497 | 1.000 |
| round0 | 20 | 0.758 | 0.813 | 0.831 | 0.822 | 0.921 | 0.486 | 0.867 |
| round1 | 35 | 0.819 | 0.745 | 0.888 | 0.810 | 0.910 | 0.580 | 0.967 |
| round2 | 50 | 0.827 | 0.752 | 0.888 | 0.814 | 0.933 | 0.547 | 1.000 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 59 / 3 / 0 / 13 / 6 | `d19_060.jpg` (điểm bất định 0,9100): xe tải ở giữa ảnh bị ngược sáng, xung quanh có nhiều xe; bóng tối và các vật thể gần nhau có thể làm model kém chắc chắn. |
| round2 | 15/15 | 45 / 1 / 0 / 2 / 4 | `d19_085.jpg` (điểm bất định 0,8406): nhiều xe với kích thước khác nhau và một người đi bộ nhỏ ở mép phải, có thể khiến model khó định vị/chấm độ tin cậy. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO**: Trên cùng bộ test 30 ảnh, mAP50 tăng từ 0.796 ở baseline lên 0.827 ở round2 (+0.030). AP50 `car` tăng 0.892 → 0.933, `truck` 0.497 → 0.547 và `pedestrian` giữ ở 1.000. Recall tăng 0.843 → 0.888, còn precision giảm nhẹ 0.765 → 0.752.
- `truck` cải thiện AP50 nhiều nhất (+0.049) nhưng vẫn thấp nhất ở round2 (0.547); bộ test chỉ có 13 box truck và còn nhầm với `car` (ví dụ `d19_070.jpg`). `pedestrian` chỉ có 5 box test nên AP50 1.000 cần được diễn giải thận trọng; chỉ số này không đồng nghĩa không có false positive.
- **Lỗi theo ID ảnh**: Bỏ sót: ở `d19_115.jpg`, nhãn có một xe `car` nhỏ bị che một phần cạnh xe lớn; round2 không có dự đoán `car` khớp box đó ở IoU ≥ 0.50. Có thể model gộp xe bị che vào box xe lớn. Nhận nhầm: ở `d19_070.jpg`, một box `truck` được dự đoán thành `car` (confidence 0.7489; IoU 0.824 với box truck). Xe nhỏ và nằm trong vùng tối có thể khiến model nhầm lớp.
- Vòng 0 có 20 ảnh trải trên cả 7 đoạn pool theo danh sách khớp với seed 42; nhãn gồm 40 box và 5 ảnh không có box. Vòng 1–2 chọn 15 ảnh mỗi vòng theo độ bất định, tập trung hơn vào ảnh nhiều vật thể: round1 có 75 box, round2 có 48; lần lượt 0 và 1 ảnh rỗng. Các lựa chọn cũng tập trung theo đoạn hơn (R07 có 6 ảnh ở round1; R08 có 5 ảnh ở round2) so với cách lấy mẫu vòng 0.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

git - Bộ test chỉ có 30 ảnh từ ba đoạn ghi, gồm 71 box `car`, 13 `truck` và 5 `pedestrian`; vì vậy kết quả có thể nhạy với từng ảnh, đặc biệt ở lớp ít mẫu. Đây là phép đo trên các đoạn ghi và điều kiện của bộ dữ liệu này, không đủ để khẳng định model tổng quát tốt cho các tuyến đường, thời tiết hay camera khác.
- Kết quả cuối hiện có là round2. `selections/round3.txt` có 15 ảnh nhưng repo chưa có nhãn hoặc kết quả train round3; lý do cá nhân dừng ở round2 không được ghi lại (N/A). Nếu có thêm hai giờ, hoàn tất gán nhãn 15 ảnh round3, train/đánh giá trên cùng bộ test cố định, rồi rà lỗi nhầm `car`/`truck` và các box bỏ sót do che khuất.
