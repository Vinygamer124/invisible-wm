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
## Báo cáo vòng 8 (2026-12-24 14:53 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.89, âm thanh 0.00 · đạt 4/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 44.8871 |
| SSIM | 0.9973 |
| MS-SSIM | 0.9976 |
| LPIPS | 0.0089 |
| DISTS | 0.0286 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 22.431 |
| SI-SDR | 22.479 |
| LSD | 1.171 |
| PESQ | 4.598 |
| STOI | 0.979 |

### Độ bền ảnh/khung video
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 98.2% | 1.8% |
| JPEG/WebP | 92.2% | 7.8% |
| H264/H265 | 67.2% | 32.8% |
| Xoay+crop | 67.8% | 32.2% |
| Phối cảnh | 67.3% | 32.7% |
| Thu nhỏ | 98.3% | 1.7% |
| Mờ | 98.1% | 1.9% |
| Nhiễu | 96.4% | 3.6% |
| Màu | 96.8% | 3.2% |
| Che vùng | 97.2% | 2.8% |
| Chụp màn hình (chuỗi) | 74.3% | 25.7% |

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 91.1% | 8.9% |
| MP3/AAC/Opus | 90.1% | 9.9% |
| Nhiễu nền | 83.5% | 16.5% |
| Lọc + EQ | 90.9% | 9.1% |
| Đổi tốc độ | 87.4% | 12.6% |
| Lệch thời điểm | 90.7% | 9.3% |
| Analog hole (giả lập) | 73.7% | 26.3% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 85.4% | 97.5% |
| Tái tạo SD-VAE | 1.0% | 70.7% |
| Tái tạo SD-VAE 2 lần | 1.0% | 68.9% |
| Attacker tự học | 85.4% | 97.2% |
| PGD hộp trắng (eps 4/255) | 0.0% | 19.3% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 42.0% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 3.1% | 91.9% |
| Dựng lại pha (Griffin-Lim) | 1.6% | 91.4% |
| Attacker tự học | 1.6% | 91.9% |
| PGD hộp trắng (eps 0.002) | 0.0% | 32.1% |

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
