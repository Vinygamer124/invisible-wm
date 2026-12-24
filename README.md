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
## Báo cáo vòng 10 (2026-12-24 18:46 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.92, âm thanh 0.00 · đạt 3/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 44.4883 |
| SSIM | 0.9967 |
| MS-SSIM | 0.9971 |
| LPIPS | 0.0101 |
| DISTS | 0.0305 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 22.075 |
| SI-SDR | 22.128 |
| LSD | 1.212 |
| PESQ | 4.593 |
| STOI | 0.978 |

### Độ bền ảnh/khung video
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 99.0% | 1.0% |
| JPEG/WebP | 93.7% | 6.3% |
| H264/H265 | 69.5% | 30.5% |
| Xoay+crop | 69.2% | 30.8% |
| Phối cảnh | 69.0% | 31.0% |
| Thu nhỏ | 98.9% | 1.1% |
| Mờ | 98.8% | 1.2% |
| Nhiễu | 97.4% | 2.6% |
| Màu | 97.8% | 2.2% |
| Che vùng | 98.3% | 1.7% |
| Chụp màn hình (chuỗi) | 76.3% | 23.7% |

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 93.4% | 6.6% |
| MP3/AAC/Opus | 92.5% | 7.5% |
| Nhiễu nền | 85.2% | 14.8% |
| Lọc + EQ | 93.3% | 6.7% |
| Đổi tốc độ | 89.6% | 10.4% |
| Lệch thời điểm | 93.2% | 6.8% |
| Analog hole (giả lập) | 75.2% | 24.8% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 88.5% | 97.8% |
| Tái tạo SD-VAE | 0.0% | 71.7% |
| Tái tạo SD-VAE 2 lần | 0.0% | 69.6% |
| Attacker tự học | 82.3% | 97.3% |
| PGD hộp trắng (eps 4/255) | 0.0% | 18.6% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 58.0% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 56.2% | 95.3% |
| Dựng lại pha (Griffin-Lim) | 37.5% | 94.6% |
| Attacker tự học | 54.7% | 95.2% |
| PGD hộp trắng (eps 0.002) | 0.0% | 32.0% |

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
