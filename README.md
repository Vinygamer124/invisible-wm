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
## Báo cáo vòng 5 (2026-12-24 08:38 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.85, âm thanh 0.00 · đạt 1/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 37.6512 |
| SSIM | 0.9897 |
| MS-SSIM | 0.9890 |
| LPIPS | 0.0404 |
| DISTS | 0.0847 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 17.448 |
| SI-SDR | 17.779 |
| LSD | 1.515 |
| PESQ | 4.537 |
| STOI | 0.972 |

### Độ bền ảnh/khung video
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 99.3% | 0.7% |
| JPEG/WebP | 98.3% | 1.7% |
| H264/H265 | 89.8% | 10.2% |
| Xoay+crop | 70.5% | 29.5% |
| Phối cảnh | 70.9% | 29.1% |
| Thu nhỏ | 99.3% | 0.7% |
| Mờ | 99.3% | 0.7% |
| Nhiễu | 99.1% | 0.9% |
| Màu | 98.0% | 2.0% |
| Che vùng | 98.6% | 1.4% |
| Chụp màn hình (chuỗi) | 82.7% | 17.3% |

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 87.2% | 12.8% |
| MP3/AAC/Opus | 86.3% | 13.7% |
| Nhiễu nền | 81.3% | 18.7% |
| Lọc + EQ | 86.4% | 13.6% |
| Đổi tốc độ | 84.7% | 15.3% |
| Lệch thời điểm | 86.7% | 13.3% |
| Analog hole (giả lập) | 74.3% | 25.7% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 93.8% | 98.9% |
| Tái tạo SD-VAE | 42.7% | 92.1% |
| Tái tạo SD-VAE 2 lần | 28.1% | 90.5% |
| Attacker tự học | 93.8% | 98.9% |
| PGD hộp trắng (eps 4/255) | 0.0% | 37.4% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 62.5% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 0.0% | 87.6% |
| Dựng lại pha (Griffin-Lim) | 0.0% | 87.1% |
| Attacker tự học | 0.0% | 87.6% |
| PGD hộp trắng (eps 0.002) | 0.0% | 32.9% |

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
