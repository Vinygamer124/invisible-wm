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
## Báo cáo vòng 7 (2026-12-24 13:04 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.91, âm thanh 0.00 · đạt 2/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 40.5137 |
| SSIM | 0.9938 |
| MS-SSIM | 0.9937 |
| LPIPS | 0.0227 |
| DISTS | 0.0583 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 20.876 |
| SI-SDR | 20.943 |
| LSD | 1.275 |
| PESQ | 4.589 |
| STOI | 0.977 |

### Độ bền ảnh/khung video
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 99.3% | 0.7% |
| JPEG/WebP | 97.2% | 2.8% |
| H264/H265 | 81.6% | 18.4% |
| Xoay+crop | 68.6% | 31.4% |
| Phối cảnh | 69.2% | 30.8% |
| Thu nhỏ | 99.3% | 0.7% |
| Mờ | 99.3% | 0.7% |
| Nhiễu | 98.8% | 1.2% |
| Màu | 98.4% | 1.6% |
| Che vùng | 98.7% | 1.3% |
| Chụp màn hình (chuỗi) | 79.9% | 20.1% |

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 90.7% | 9.3% |
| MP3/AAC/Opus | 89.8% | 10.2% |
| Nhiễu nền | 83.6% | 16.4% |
| Lọc + EQ | 90.2% | 9.8% |
| Đổi tốc độ | 87.5% | 12.5% |
| Lệch thời điểm | 90.5% | 9.5% |
| Analog hole (giả lập) | 74.2% | 25.8% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 95.8% | 99.3% |
| Tái tạo SD-VAE | 17.7% | 85.5% |
| Tái tạo SD-VAE 2 lần | 11.5% | 83.2% |
| Attacker tự học | 95.8% | 99.3% |
| PGD hộp trắng (eps 4/255) | 0.0% | 28.4% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 73.9% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 6.2% | 92.4% |
| Dựng lại pha (Griffin-Lim) | 6.2% | 91.9% |
| Attacker tự học | 6.2% | 92.4% |
| PGD hộp trắng (eps 0.002) | 0.0% | 33.8% |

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
