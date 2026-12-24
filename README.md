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
## Báo cáo vòng 4 (2026-12-24 06:31 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.70, âm thanh 0.00 · đạt 2/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 37.7793 |
| SSIM | 0.9912 |
| MS-SSIM | 0.9906 |
| LPIPS | 0.0331 |
| DISTS | 0.0756 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 17.235 |
| SI-SDR | 17.645 |
| LSD | 1.496 |
| PESQ | 4.538 |
| STOI | 0.971 |

### Độ bền ảnh/khung video
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 99.0% | 1.0% |
| JPEG/WebP | 97.0% | 3.0% |
| H264/H265 | 82.3% | 17.7% |
| Xoay+crop | 69.3% | 30.7% |
| Phối cảnh | 69.1% | 30.9% |
| Thu nhỏ | 99.0% | 1.0% |
| Mờ | 99.0% | 1.0% |
| Nhiễu | 98.5% | 1.5% |
| Màu | 97.1% | 2.9% |
| Che vùng | 97.1% | 2.9% |
| Chụp màn hình (chuỗi) | 80.5% | 19.5% |

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 84.9% | 15.1% |
| MP3/AAC/Opus | 83.9% | 16.1% |
| Nhiễu nền | 79.6% | 20.4% |
| Lọc + EQ | 84.6% | 15.4% |
| Đổi tốc độ | 82.9% | 17.1% |
| Lệch thời điểm | 84.5% | 15.5% |
| Analog hole (giả lập) | 71.8% | 28.2% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 90.6% | 98.3% |
| Tái tạo SD-VAE | 26.0% | 88.4% |
| Tái tạo SD-VAE 2 lần | 14.6% | 86.6% |
| Attacker tự học | 89.6% | 98.3% |
| PGD hộp trắng (eps 4/255) | 0.0% | 36.0% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 42.0% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 0.0% | 83.4% |
| Dựng lại pha (Griffin-Lim) | 0.0% | 82.7% |
| Attacker tự học | 0.0% | 83.4% |
| PGD hộp trắng (eps 0.002) | 0.0% | 38.5% |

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
