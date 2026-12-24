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
## Báo cáo vòng 11 (2026-12-24 20:38 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.92, âm thanh 0.00 · đạt 4/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 46.9135 |
| SSIM | 0.9978 |
| MS-SSIM | 0.9983 |
| LPIPS | 0.0066 |
| DISTS | 0.0185 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 23.032 |
| SI-SDR | 23.066 |
| LSD | 1.151 |
| PESQ | 4.598 |
| STOI | 0.979 |

### Độ bền ảnh/khung video
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 97.6% | 2.4% |
| JPEG/WebP | 86.1% | 13.9% |
| H264/H265 | 60.0% | 40.0% |
| Xoay+crop | 68.8% | 31.2% |
| Phối cảnh | 68.3% | 31.7% |
| Thu nhỏ | 97.5% | 2.5% |
| Mờ | 97.5% | 2.5% |
| Nhiễu | 94.5% | 5.5% |
| Màu | 96.1% | 3.9% |
| Che vùng | 96.6% | 3.4% |
| Chụp màn hình (chuỗi) | 72.0% | 28.0% |

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 94.5% | 5.5% |
| MP3/AAC/Opus | 93.3% | 6.7% |
| Nhiễu nền | 86.0% | 14.0% |
| Lọc + EQ | 94.3% | 5.7% |
| Đổi tốc độ | 90.2% | 9.8% |
| Lệch thời điểm | 94.4% | 5.6% |
| Analog hole (giả lập) | 74.9% | 25.1% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 76.0% | 96.9% |
| Tái tạo SD-VAE | 0.0% | 58.8% |
| Tái tạo SD-VAE 2 lần | 0.0% | 58.1% |
| Attacker tự học | 65.6% | 95.8% |
| PGD hộp trắng (eps 4/255) | 0.0% | 13.5% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 45.5% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 90.6% | 97.8% |
| Dựng lại pha (Griffin-Lim) | 82.8% | 97.2% |
| Attacker tự học | 90.6% | 97.7% |
| PGD hộp trắng (eps 0.002) | 0.0% | 33.2% |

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
