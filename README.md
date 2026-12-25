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

## Video showcase
Tự chạy sau mỗi vòng train (hoặc Actions → **3-showcase** → Run workflow). Video 1080p nằm ở Release `showcase`.
Chép ảnh, video, âm thanh của bạn vào `showcase/media/` để video đẹp hơn (`music.mp3` để thay nhạc nền).
Kết quả đọc được/không đọc được trong video là kết quả đọc thật.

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

<!--SHOWCASE-->
## Showcase
[![Showcase](https://github.com/Vinygamer124/invisible-wm/blob/media/preview.gif?raw=true&t=1798230046)](https://github.com/Vinygamer124/invisible-wm/releases/download/showcase/showcase.mp4)

▶ Bấm vào ảnh để tải video đầy đủ có âm thanh.
<!--/SHOWCASE-->

<!--REPORT-->
## Báo cáo vòng 10 (2026-12-25 19:41 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.35, âm thanh 0.00 · đạt 3/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 43.9673 |
| SSIM | 0.9960 |
| MS-SSIM | 0.9962 |
| LPIPS | 0.0163 |
| DISTS | 0.0400 |
| Dồn cục (ô mạnh nhất / TB) | 1.9596 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 24.951 |
| SI-SDR | 25.026 |
| LSD | 1.156 |
| PESQ | 4.603 |
| STOI | 0.996 |

### Trước / sau (mốc vòng 6, cùng ảnh, cùng seed)
| Chỉ số | Trước | Sau |
|---|---|---|
| PSNR | 43.6041 | 43.9679 |
| SSIM | 0.9977 | 0.9960 |
| LPIPS | 0.0126 | 0.0161 |

| Tấn công | Bit acc trước | Bit acc sau | Bit acc (chọn hướng) sau | Đọc đúng ID trước | Đọc đúng ID sau |
|---|---|---|---|---|---|
| Không tấn công | 96.7% | 95.8% | 95.8% | 76.0% | 69.8% |
| JPEG/WebP | 90.5% | 86.7% | 86.0% | 20.8% | 16.7% |
| H264/H265 | 79.1% | 72.4% | 65.7% | 3.1% | 0.0% |
| Xoay+crop | 58.1% | 60.2% | 53.5% | 0.0% | 0.0% |
| Phối cảnh | 59.5% | 60.8% | 54.6% | 0.0% | 0.0% |
| Thu nhỏ | 96.8% | 96.0% | 96.0% | 74.0% | 70.8% |
| Mờ | 96.2% | 95.5% | 95.5% | 70.8% | 67.7% |
| Nhiễu | 94.5% | 92.4% | 92.4% | 49.0% | 32.3% |
| Màu | 94.1% | 92.8% | 92.2% | 52.1% | 52.1% |
| Che vùng | 94.8% | 93.9% | 93.9% | 56.2% | 51.0% |
| Chụp màn hình (chuỗi) | 68.5% | 69.6% | 60.4% | 0.0% | 0.0% |
| motion_blur *(mới)* | 96.0% | 95.1% | 95.1% | 62.5% | 63.5% |
| lens *(mới)* | 72.2% | 74.3% | 65.6% | 12.5% | 12.5% |
| rot90 *(mới)* | 51.1% | 50.0% | 95.8% | 76.0% | 69.8% |
| vflip *(mới)* | 51.5% | 51.5% | 95.8% | 76.0% | 69.8% |
| gray *(mới)* | 95.0% | 94.6% | 94.6% | 55.2% | 55.2% |
| hue *(mới)* | 60.8% | 62.8% | 61.9% | 2.1% | 2.1% |
| channel_swap *(mới)* | 52.4% | 57.3% | 58.3% | 10.4% | 11.5% |
| small_crop *(mới)* | 57.1% | 56.0% | 53.5% | 0.0% | 0.0% |
| overlay *(mới)* | 75.7% | 82.2% | 82.0% | 2.1% | 4.2% |
| collage *(mới)* | 96.3% | 95.6% | 95.6% | 68.8% | 64.6% |
| salt_pepper *(mới)* | 96.5% | 95.5% | 95.5% | 72.9% | 64.6% |
| vignette *(mới)* | 96.5% | 95.8% | 95.8% | 72.9% | 69.8% |
| upscale_sharpen *(mới)* | 96.7% | 95.7% | 95.7% | 75.0% | 69.8% |
| Nghiêng 3D (dọc/ngang) *(mới)* | 62.5% | 65.4% | 56.8% | 0.0% | 0.0% |

Không cập nhật best.pt: tụt quá ngưỡng ở H264/H265.

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 93.3% | 6.7% |
| MP3/AAC/Opus | 91.9% | 8.1% |
| Nhiễu nền | 88.6% | 11.4% |
| Lọc + EQ | 92.8% | 7.2% |
| Đổi tốc độ | 88.9% | 11.1% |
| Lệch thời điểm | 92.9% | 7.1% |
| Analog hole (giả lập) | 68.8% | 31.2% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 69.8% | 95.8% |
| Tái tạo SD-VAE | 1.0% | 72.2% |
| Tái tạo SD-VAE 2 lần | 0.0% | 71.1% |
| Attacker tự học | 6.2% | 88.9% |
| PGD hộp trắng (eps 4/255) | 0.0% | 19.5% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 42.0% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 87.5% | 95.9% |
| Dựng lại pha (Griffin-Lim) | 84.4% | 95.7% |
| Attacker tự học | 89.1% | 95.9% |
| PGD hộp trắng (eps 0.002) | 0.0% | 30.1% |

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
