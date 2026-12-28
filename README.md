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

<<<<<<< HEAD
=======
<!--SHOWCASE-->
## Showcase
[![Showcase](https://github.com/Vinygamer124/invisible-wm/blob/media/preview.gif?raw=true&t=1798471425)](https://github.com/Vinygamer124/invisible-wm/releases/download/showcase/showcase.mp4)

▶ Bấm vào ảnh để tải video đầy đủ có âm thanh.
<!--/SHOWCASE-->

>>>>>>> branch 'main' of https://github.com/Vinygamer124/invisible-wm.git
<!--REPORT-->
## Báo cáo vòng 10 (2026-12-28 20:28 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.00, âm thanh 1.00 · đạt 1/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 32.1674 |
| SSIM | 0.9693 |
| MS-SSIM | 0.9826 |
| LPIPS | 0.0580 |
| DISTS | 0.0974 |
| Dồn cục (ô mạnh nhất / TB) | 1.2537 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 18.498 |
| SI-SDR | 18.799 |
| LSD | 1.524 |
| PESQ | 4.541 |
| STOI | 0.988 |

### Trước / sau (mốc vòng 1, cùng ảnh, cùng seed)
| Chỉ số | Trước | Sau |
|---|---|---|
| PSNR | 30.6628 | 32.1550 |
| SSIM | 0.9828 | 0.9685 |
| LPIPS | 0.0187 | 0.0629 |

| Tấn công | Bit acc trước | Bit acc sau | Bit acc (chọn hướng) sau | Đọc đúng ID trước | Đọc đúng ID sau |
|---|---|---|---|---|---|
| Không tấn công | 46.7% | 38.5% | 40.8% | 0.0% | 0.0% |
| JPEG/WebP | 46.7% | 38.5% | 40.9% | 0.0% | 0.0% |
| H264/H265 | 46.7% | 38.5% | 40.9% | 0.0% | 0.0% |
| Xoay+crop | 46.8% | 38.7% | 41.3% | 0.0% | 0.0% |
| Phối cảnh | 46.9% | 38.2% | 40.7% | 0.0% | 0.0% |
| Thu nhỏ | 46.7% | 38.6% | 40.8% | 0.0% | 0.0% |
| Mờ | 46.5% | 38.6% | 40.9% | 0.0% | 0.0% |
| Nhiễu | 46.7% | 38.6% | 40.9% | 0.0% | 0.0% |
| Màu | 47.0% | 38.8% | 41.3% | 0.0% | 0.0% |
| Che vùng | 46.7% | 38.4% | 41.0% | 0.0% | 0.0% |
| Chụp màn hình (chuỗi) | 46.3% | 38.7% | 40.7% | 0.0% | 0.0% |
| motion_blur *(mới)* | 46.7% | 38.6% | 41.0% | 0.0% | 0.0% |
| lens *(mới)* | 46.7% | 38.6% | 41.3% | 0.0% | 0.0% |
| rot90 *(mới)* | 46.5% | 39.0% | 40.8% | 0.0% | 0.0% |
| vflip *(mới)* | 46.6% | 39.4% | 40.8% | 0.0% | 0.0% |
| gray *(mới)* | 46.7% | 38.4% | 41.0% | 0.0% | 0.0% |
| hue *(mới)* | 46.7% | 38.3% | 40.5% | 0.0% | 0.0% |
| channel_swap *(mới)* | 46.7% | 38.6% | 40.9% | 0.0% | 0.0% |
| small_crop *(mới)* | 46.6% | 38.1% | 41.1% | 0.0% | 0.0% |
| overlay *(mới)* | 46.9% | 38.4% | 40.3% | 0.0% | 0.0% |
| collage *(mới)* | 46.8% | 38.7% | 41.1% | 0.0% | 0.0% |
| salt_pepper *(mới)* | 46.9% | 38.6% | 40.9% | 0.0% | 0.0% |
| vignette *(mới)* | 46.3% | 38.2% | 39.1% | 0.0% | 0.0% |
| upscale_sharpen *(mới)* | 46.6% | 38.6% | 40.9% | 0.0% | 0.0% |
| Nghiêng 3D (dọc/ngang) *(mới)* | 46.7% | 38.3% | 40.9% | 0.0% | 0.0% |

Không cập nhật best.pt: tụt quá ngưỡng ở Không tấn công, JPEG/WebP, H264/H265, Xoay+crop, Phối cảnh, Thu nhỏ, Mờ, Nhiễu, Màu, Che vùng, Chụp màn hình (chuỗi), motion_blur, lens, rot90, vflip, gray, hue, channel_swap, small_crop, overlay, collage, salt_pepper, vignette, upscale_sharpen, Nghiêng 3D (dọc/ngang).

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 95.9% | 4.1% |
| MP3/AAC/Opus | 95.2% | 4.8% |
| Nhiễu nền | 93.5% | 6.5% |
| Lọc + EQ | 95.8% | 4.2% |
| Đổi tốc độ | 92.6% | 7.4% |
| Lệch thời điểm | 95.3% | 4.7% |
| Analog hole (giả lập) | 78.3% | 21.7% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 0.0% | 38.5% |
| Tái tạo SD-VAE | 0.0% | 38.7% |
| Tái tạo SD-VAE 2 lần | 0.0% | 38.7% |
| Attacker tự học | 0.0% | 38.5% |
| PGD hộp trắng (eps 4/255) | 0.0% | 36.7% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 0.0% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 89.1% | 97.4% |
| Dựng lại pha (Griffin-Lim) | 89.1% | 97.3% |
| Attacker tự học | 92.2% | 97.5% |
| PGD hộp trắng (eps 0.002) | 0.0% | 28.4% |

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
