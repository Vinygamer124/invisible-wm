# Báo cáo cải tiến thuỷ vân (bản v13)

**Chưa train model thật, nên chưa có số "sau".** File zip không kèm checkpoint; môi trường làm việc không tải được
trọng số LPIPS/DISTS/SD-VAE/TAESD và chỉ có 2 nhân CPU. Lần chạy 2-train tiếp theo sẽ tự điền bảng vào README.

## Trước / sau (ảnh)
"Trước" là số bạn cung cấp ở vòng 12.

| Chỉ số | Trước | Sau |
|---|---|---|
| PSNR | 47,8 dB | chưa đo (mã ép từng ảnh vào 42,5–44,5 dB trước khi làm tròn 8 bit) |
| SSIM / LPIPS | không có số | chưa đo |
| Đọc đúng ID, không tấn công | 74% | chưa đo |
| H264/H265 (bit acc) | 55,8% | chưa đo |
| Xoay+crop (bit acc) | 68,4% | chưa đo |
| Phối cảnh (bit acc) | 67,2% | chưa đo |
| Chụp màn hình (bit acc) | 68,2% | chưa đo |
| Giả mạo bằng chép thuỷ vân | 55,7% | chưa đo |

## Từng tấn công mới
| Tấn công | Cách xử lý | Mở ở đợt | Điểm |
|---|---|---|---|
| Mờ chuyển động | train | 1 | chưa đo |
| Ảnh xám | train | 1 | chưa đo |
| Muối tiêu | train | 1 | chưa đo |
| Tối góc | train | 2 | chưa đo |
| Đổi hue | train | 2 | chưa đo |
| Hoán kênh màu | train | 2 | chưa đo |
| Upscale rồi làm nét | train | 3 | chưa đo |
| Chèn chữ/sticker/viền | train | 3 | chưa đo |
| Ghép ô (thay 1–3 ô của lưới 3x3 bằng ảnh khác) | train | 4 | chưa đo |
| Méo ống kính | train | 4 | chưa đo |
| Crop nhỏ (giữ từ 45% mỗi cạnh) | train | 5 | chưa đo |
| Xoay 90/180/270 | thử 8 hướng khi đọc, không train | – | chưa đo |
| Lật dọc | thử 8 hướng khi đọc, không train | – | chưa đo |

Nếu "ghép ô" của bạn là đặt cả ảnh thành một ô trong ảnh ghép lớn thì đó là bài toán khác (cần dò vị trí ô), chưa làm.

## Thay đổi
1. **Chất lượng** (`models.py`, `train.py`)
   - Phần dư được co giãn để PSNR nằm trong dải cho phép.
   - Mặt nạ mới: vùng phẳng 0,25, vùng chi tiết tới 1,75. Giảm sắc độ còn 35%.
   - Hai thay đổi ở dòng trên được chuyển dần qua `mix_steps` bước để checkpoint cũ không bị sốc.
   - Thêm loss phạt đốm tần số thấp và lệch màu.
   - `wq` tăng khi PSNR/SSIM/LPIPS không đạt, giảm khi dư hoặc khi đọc kém mà ảnh vẫn đạt.
2. **Độ bền**
   - H264/H265 và JPEG: chiều thuận vẫn dùng codec thật, gradient đi qua mô hình DCT 4:2:0 (trước đây encoder không "thấy" codec).
   - Bộ nắn ảnh (STN) trước bộ giải mã, được dạy bằng ma trận biến đổi đã biết.
   - Thêm tấn công tổng hợp "chụp màn hình". Mỗi batch chia nhóm, một nhóm luôn dành cho 4 kiểu yếu.
3. **Curriculum**: mỗi đợt 2–3 kiểu, cường độ 0,2 → 1,0. Kiểu cũ tụt quá 3 điểm thì giảm cường độ kiểu mới và tăng tần suất kiểu bị tụt.
   `best.pt` không được cập nhật khi có tụt. Đây là cơ chế kiểm soát, **không bảo đảm tuyệt đối**.
4. **Chống chép**: thêm loss buộc phần dư dán sang ảnh khác cho kết quả đoán mò. Hiệu quả chưa biết;
   có thể kéo ngược độ bền crop/ghép ô. Nếu vậy, giảm `forge_weight`.
5. **wm.py**: thêm `--strength` (0,25–3), in PSNR khi nhúng ảnh, đọc 8 hướng cho cả ảnh và video.
6. **Sửa lỗi có sẵn**: model fp16 âm thanh của bản gốc xuất ra không nạp được.
7. **Báo cáo/CI**: đo mốc "trước" một lần (`reports/before.json`), bảng từng tấn công, giới hạn phút train còn 300.

Phần train âm thanh không đổi.

## Đã thử
- `tests/smoke.py`: 30 hàm tấn công ảnh đúng kích thước, gradient hữu hạn (`flip` không ngẫu nhiên lật thì trả nguyên ảnh).
  Ma trận xoay/phối cảnh/crop đúng chiều.
- Checkpoint tạo bằng mã gốc (khởi tạo ngẫu nhiên, có optimizer): nạp được; ở chế độ cũ đầu ra lệch 0,0.
- Chạy vài vòng ngắn: mốc trước → train → đánh giá → xuất ONNX, trên ảnh tổng hợp.
- 12 file ONNX nạp được; encoder/decoder ảnh khớp PyTorch.
- `wm.py` nhúng và đọc chạy hết đường với ảnh/video/âm thanh (model chưa train nên không đọc ra ID, đúng như dự kiến).

## Chưa thử
- Train hội tụ: cả train tiếp từ checkpoint thật của bạn lẫn train từ đầu.
- LPIPS, DISTS, PESQ, STOI, SD-VAE thật (thay bằng hàm giả khi chạy thử); TAESD (`regen`) bỏ qua.
- Workflow trên GitHub Actions, GPU.
- Báo nhầm: thử 0/320 với model ngẫu nhiên. Giờ đọc 8 hướng thay vì 5, xác suất lý thuyết khoảng 6e-7 mỗi ảnh
  (nhỏ, không phải bằng 0). Cần xem số trong báo cáo CI.

## Lưu ý khi train tiếp
- **Không cần train lại từ đầu.** Sao lưu Release `checkpoint` trước, vì điểm số được tính lại và `best.pt` sẽ bị ghi đè.
- Cột "Đọc đúng ID" của holdout nay dùng 8 hướng, không so trực tiếp được với số cũ.
- Trên máy thử 2 nhân, một bước ảnh mất khoảng 3,75 giây. Đi hết 5 đợt cần ít nhất khoảng 20.000 bước,
  tức hàng chục vòng 90 phút nếu CPU tương đương. Nên dùng GPU, hoặc giảm `curriculum.every`.
