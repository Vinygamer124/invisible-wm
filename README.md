# Invisible Watermark (ảnh · video · âm thanh)

## Chạy
1. Tạo repo mới, đẩy toàn bộ file này lên nhánh mặc định.
2. Settings → Actions → General → Workflow permissions → **Read and write**.
3. Actions → **1-setup** → Run workflow. Nó tải dữ liệu rồi tự gọi **2-train**, train nối vòng đến khi dừng.
4. Model ở Release `model` (ONNX fp32/fp16/int8 + pth).

Muốn dừng: tắt workflow `2-train` hoặc huỷ run. Train lại từ đầu: xoá `state.json` và Release `checkpoint`.

## Dùng
```bash
pip install numpy pillow onnxruntime     # cần thêm ffmpeg
unzip model.zip -d export
python wm.py embed  goc.mp4 da_nhung.mp4 --key "khoa-bi-mat-dai" --id 1234
python wm.py detect da_nhung.mp4 --key "khoa-bi-mat-dai"
# --strength 0.25..3 (mặc định 1): 1.5 => PSNR ảnh giảm ~3,5 dB, 0.7 => tăng ~3 dB
python wm.py embed goc.png ra.png --key "khoa-bi-mat-dai" --id 1234 --strength 1.3
python -m tests.smoke     # thử nhanh các hàm tấn công (cần torch + ffmpeg)
```

## Train tiếp từ checkpoint cũ
Chép đè mã mới, **giữ nguyên** `state.json` và Release `checkpoint` (nên tải một bản sao trước), rồi chạy **2-train**.
Vòng đầu sẽ đo mốc "trước" vào `reports/before.json`.

## Giới hạn cần biết
- Runner miễn phí của GitHub chỉ có CPU: train tới chất lượng cao có thể mất rất nhiều vòng hoặc không đạt. Nên dùng runner GPU self-hosted.
- Không thuỷ vân nào chịu được mọi tấn công (tái tạo bằng AI sinh ảnh, crop quá nhỏ, cắt ghép mạnh...). "Không thấy được" được đo bằng chỉ số, không phải bảo đảm tuyệt đối.
- Analog hole được **giả lập** khi train; hãy tự thử bằng loa + micro, màn hình + camera thật.
- Video: xoay/crop mạnh và đổi tốc độ làm giảm khả năng đọc. Âm thanh cần ít nhất 1 giây, càng dài càng chắc.
- Key bảo vệ nội dung payload và việc xác thực; ai có model vẫn có thể cố xoá thuỷ vân. Giữ model riêng tư nếu cần chống xoá.
- Repo public thì dataset, model trong Release cũng public. Kiểm tra giấy phép dataset trước khi dùng thương mại.

<!--REPORT-->
## Báo cáo vòng 12 (2026-12-24 22:47 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.90, âm thanh 0.20 · đạt 4/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 47.8032 |
| SSIM | 0.9982 |
| MS-SSIM | 0.9986 |
| LPIPS | 0.0048 |
| DISTS | 0.0154 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 21.752 |
| SI-SDR | 21.784 |
| LSD | 1.300 |
| PESQ | 4.581 |
| STOI | 0.977 |

### Độ bền ảnh/khung video
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 96.7% | 3.3% |
| JPEG/WebP | 80.4% | 19.6% |
| H264/H265 | 55.8% | 44.2% |
| Xoay+crop | 68.4% | 31.6% |
| Phối cảnh | 67.2% | 32.8% |
| Thu nhỏ | 96.4% | 3.6% |
| Mờ | 96.4% | 3.6% |
| Nhiễu | 92.2% | 7.8% |
| Màu | 94.5% | 5.5% |
| Che vùng | 95.1% | 4.9% |
| Chụp màn hình (chuỗi) | 68.2% | 31.8% |

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 94.5% | 5.5% |
| MP3/AAC/Opus | 93.5% | 6.5% |
| Nhiễu nền | 87.3% | 12.7% |
| Lọc + EQ | 94.1% | 5.9% |
| Đổi tốc độ | 90.6% | 9.4% |
| Lệch thời điểm | 94.2% | 5.8% |
| Analog hole (giả lập) | 78.0% | 22.0% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 74.0% | 97.1% |
| Tái tạo SD-VAE | 0.0% | 55.4% |
| Tái tạo SD-VAE 2 lần | 0.0% | 54.9% |
| Attacker tự học | 67.7% | 96.3% |
| PGD hộp trắng (eps 4/255) | 0.0% | 18.4% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 55.7% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 89.1% | 97.3% |
| Dựng lại pha (Griffin-Lim) | 79.7% | 96.6% |
| Attacker tự học | 89.1% | 97.2% |
| PGD hộp trắng (eps 0.002) | 0.0% | 34.6% |

### Bằng chứng
| Trước | Sau | Sai khác ×20 |
|---|---|---|
| ![](reports/img0_before.png) | ![](reports/img0_after.png) | ![](reports/img0_diff_x20.png) |
| ![](reports/img1_before.png) | ![](reports/img1_after.png) | ![](reports/img1_diff_x20.png) |
| ![](reports/img2_before.png) | ![](reports/img2_after.png) | ![](reports/img2_diff_x20.png) |

Phóng to 6 lần (trái: gốc, phải: đã nhúng)

![](reports/img0_zoom.png)

![](reports/spectrogram.png)

[Audio trước](reports/audio_before.wav) · [Audio sau](reports/audio_after.wav) · [Video trước](reports/video_before.mp4) · [Video sau](reports/video_after.mp4) · [Video + âm thanh đã nhúng](reports/video_av_after.mp4)
<!--/REPORT-->
