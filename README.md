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
[![Showcase](https://github.com/Vinygamer124/invisible-wm/blob/media/preview.gif?raw=true&t=1798223675)](https://github.com/Vinygamer124/invisible-wm/releases/download/showcase/showcase.mp4)

▶ Bấm vào ảnh để tải video đầy đủ có âm thanh.
<!--/SHOWCASE-->

<!--REPORT-->
## Báo cáo vòng 9 (2026-12-25 18:01 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.35, âm thanh 0.00 · đạt 3/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 43.8933 |
| SSIM | 0.9959 |
| MS-SSIM | 0.9964 |
| LPIPS | 0.0154 |
| DISTS | 0.0382 |
| Dồn cục (ô mạnh nhất / TB) | 2.0574 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 24.846 |
| SI-SDR | 24.930 |
| LSD | 1.102 |
| PESQ | 4.601 |
| STOI | 0.996 |

### Trước / sau (mốc vòng 6, cùng ảnh, cùng seed)
| Chỉ số | Trước | Sau |
|---|---|---|
| PSNR | 43.6041 | 43.8953 |
| SSIM | 0.9977 | 0.9959 |
| LPIPS | 0.0126 | 0.0153 |

| Tấn công | Bit acc trước | Bit acc sau | Bit acc (chọn hướng) sau | Đọc đúng ID trước | Đọc đúng ID sau |
|---|---|---|---|---|---|
| Không tấn công | 96.7% | 86.7% | 86.7% | 76.0% | 2.1% |
| JPEG/WebP | 90.5% | 78.4% | 77.1% | 20.8% | 1.0% |
| H264/H265 | 79.1% | 66.3% | 60.6% | 3.1% | 0.0% |
| Xoay+crop | 58.1% | 57.9% | 49.7% | 0.0% | 0.0% |
| Phối cảnh | 59.5% | 57.2% | 50.6% | 0.0% | 0.0% |
| Thu nhỏ | 96.8% | 86.8% | 86.8% | 74.0% | 1.0% |
| Mờ | 96.2% | 86.8% | 86.8% | 70.8% | 2.1% |
| Nhiễu | 94.5% | 83.0% | 82.5% | 49.0% | 1.0% |
| Màu | 94.1% | 83.9% | 83.5% | 52.1% | 3.1% |
| Che vùng | 94.8% | 84.3% | 83.4% | 56.2% | 2.1% |
| Chụp màn hình (chuỗi) | 68.5% | 64.8% | 55.4% | 0.0% | 0.0% |
| motion_blur *(mới)* | 96.0% | 86.2% | 86.0% | 62.5% | 1.0% |
| lens *(mới)* | 72.2% | 75.1% | 68.9% | 12.5% | 6.2% |
| rot90 *(mới)* | 51.1% | 49.0% | 86.7% | 76.0% | 2.1% |
| vflip *(mới)* | 51.5% | 48.4% | 86.7% | 76.0% | 2.1% |
| gray *(mới)* | 95.0% | 83.2% | 83.0% | 55.2% | 0.0% |
| hue *(mới)* | 60.8% | 58.1% | 57.1% | 2.1% | 0.0% |
| channel_swap *(mới)* | 52.4% | 53.2% | 54.0% | 10.4% | 0.0% |
| small_crop *(mới)* | 57.1% | 52.9% | 49.6% | 0.0% | 0.0% |
| overlay *(mới)* | 75.7% | 73.2% | 72.1% | 2.1% | 0.0% |
| collage *(mới)* | 96.3% | 86.2% | 86.2% | 68.8% | 1.0% |
| salt_pepper *(mới)* | 96.5% | 86.4% | 86.2% | 72.9% | 2.1% |
| vignette *(mới)* | 96.5% | 86.5% | 86.5% | 72.9% | 1.0% |
| upscale_sharpen *(mới)* | 96.7% | 86.7% | 86.7% | 75.0% | 2.1% |
| Nghiêng 3D (dọc/ngang) *(mới)* | 62.5% | 62.4% | 54.2% | 0.0% | 0.0% |

Không cập nhật best.pt: tụt quá ngưỡng ở Không tấn công, JPEG/WebP, H264/H265, Thu nhỏ, Mờ, Nhiễu, Màu, Che vùng, Chụp màn hình (chuỗi), motion_blur, rot90, vflip, gray, collage, salt_pepper, vignette, upscale_sharpen.

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 92.0% | 8.0% |
| MP3/AAC/Opus | 91.1% | 8.9% |
| Nhiễu nền | 87.2% | 12.8% |
| Lọc + EQ | 91.9% | 8.1% |
| Đổi tốc độ | 87.4% | 12.6% |
| Lệch thời điểm | 91.6% | 8.4% |
| Analog hole (giả lập) | 68.2% | 31.8% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 2.1% | 86.7% |
| Tái tạo SD-VAE | 0.0% | 65.7% |
| Tái tạo SD-VAE 2 lần | 0.0% | 64.6% |
| Attacker tự học | 0.0% | 80.8% |
| PGD hộp trắng (eps 4/255) | 0.0% | 22.5% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 1.1% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 56.2% | 94.3% |
| Dựng lại pha (Griffin-Lim) | 39.1% | 93.8% |
| Attacker tự học | 56.2% | 94.3% |
| PGD hộp trắng (eps 0.002) | 0.0% | 28.6% |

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
