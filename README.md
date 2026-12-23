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
```

## Giới hạn cần biết
- Runner miễn phí của GitHub chỉ có CPU: train tới chất lượng cao có thể mất rất nhiều vòng hoặc không đạt. Nên dùng runner GPU self-hosted.
- Không thuỷ vân nào chịu được mọi tấn công (tái tạo bằng AI sinh ảnh, crop quá nhỏ, cắt ghép mạnh...). "Không thấy được" được đo bằng chỉ số, không phải bảo đảm tuyệt đối.
- Analog hole được **giả lập** khi train; hãy tự thử bằng loa + micro, màn hình + camera thật.
- Video: xoay/crop mạnh và đổi tốc độ làm giảm khả năng đọc. Âm thanh cần ít nhất 1 giây, càng dài càng chắc.
- Key bảo vệ nội dung payload và việc xác thực; ai có model vẫn có thể cố xoá thuỷ vân. Giữ model riêng tư nếu cần chống xoá.
- Repo public thì dataset, model trong Release cũng public. Kiểm tra giấy phép dataset trước khi dùng thương mại.

<!--REPORT-->
## Báo cáo vòng 5 (2026-12-23 19:49 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.00, âm thanh 0.00 · đạt 5/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 100.0000 |
| SSIM | 1.0000 |
| MS-SSIM | 1.0000 |
| LPIPS | 0.0000 |
| DISTS | -0.0000 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 85.430 |
| SI-SDR | 90.202 |
| LSD | 0.002 |
| PESQ | 4.644 |
| STOI | 0.984 |

### Độ bền ảnh/khung video
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 49.9% | 50.1% |
| JPEG/WebP | 49.9% | 50.1% |
| H264/H265 | 49.9% | 50.1% |
| Xoay+crop | 49.9% | 50.1% |
| Phối cảnh | 49.8% | 50.2% |
| Thu nhỏ | 49.8% | 50.2% |
| Mờ | 50.0% | 50.0% |
| Nhiễu | 49.9% | 50.1% |
| Màu | 49.7% | 50.3% |
| Che vùng | 50.3% | 49.7% |
| Chụp màn hình (chuỗi) | 50.0% | 50.0% |

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 49.9% | 50.1% |
| MP3/AAC/Opus | 50.2% | 49.8% |
| Nhiễu nền | 50.3% | 49.7% |
| Lọc + EQ | 50.4% | 49.6% |
| Đổi tốc độ | 49.9% | 50.1% |
| Lệch thời điểm | 50.0% | 50.0% |
| Analog hole (giả lập) | 49.9% | 50.1% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 0.0% | 52.0% |
| Tái tạo SD-VAE | 0.0% | 51.7% |
| Tái tạo SD-VAE 2 lần | 0.0% | 51.8% |
| Attacker tự học | 0.0% | 51.9% |
| PGD hộp trắng (eps 4/255) | 0.0% | 49.0% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 0.0% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 0.0% | 51.1% |
| Dựng lại pha (Griffin-Lim) | 0.0% | 51.1% |
| Attacker tự học | 0.0% | 51.2% |
| PGD hộp trắng (eps 0.002) | 0.0% | 41.5% |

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
