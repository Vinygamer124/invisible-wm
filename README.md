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
[![Showcase](https://github.com/Vinygamer124/invisible-wm/blob/media/preview.gif?raw=true&t=1798204906)](https://github.com/Vinygamer124/invisible-wm/releases/download/showcase/showcase.mp4)

▶ Bấm vào ảnh để tải video đầy đủ có âm thanh.
<!--/SHOWCASE-->

<!--REPORT-->
## Báo cáo vòng 6 (2026-12-25 12:56 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.35, âm thanh 0.00 · đạt 3/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 43.6534 |
| SSIM | 0.9976 |
| MS-SSIM | 0.9975 |
| LPIPS | 0.0126 |
| DISTS | 0.0247 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 21.059 |
| SI-SDR | 21.183 |
| LSD | 1.245 |
| PESQ | 4.578 |
| STOI | 0.993 |

### Trước / sau (cùng ảnh, cùng seed)
| Chỉ số | Trước | Sau |
|---|---|---|
| PSNR | nan | 43.6041 |
| SSIM | nan | 0.9977 |
| LPIPS | nan | 0.0126 |

| Tấn công | Bit acc trước | Bit acc sau | Bit acc (chọn hướng) sau | Đọc đúng ID trước | Đọc đúng ID sau |
|---|---|---|---|---|---|
| Không tấn công | chưa đo | 96.7% | 96.7% | chưa đo | 76.0% |
| JPEG/WebP | chưa đo | 90.5% | 89.4% | chưa đo | 20.8% |
| H264/H265 | chưa đo | 79.1% | 72.0% | chưa đo | 3.1% |
| Xoay+crop | chưa đo | 58.1% | 54.1% | chưa đo | 0.0% |
| Phối cảnh | chưa đo | 59.5% | 53.3% | chưa đo | 0.0% |
| Thu nhỏ | chưa đo | 96.8% | 96.8% | chưa đo | 74.0% |
| Mờ | chưa đo | 96.2% | 96.2% | chưa đo | 70.8% |
| Nhiễu | chưa đo | 94.5% | 94.5% | chưa đo | 49.0% |
| Màu | chưa đo | 94.1% | 93.1% | chưa đo | 52.1% |
| Che vùng | chưa đo | 94.8% | 94.4% | chưa đo | 56.2% |
| Chụp màn hình (chuỗi) | chưa đo | 68.5% | 60.7% | chưa đo | 0.0% |
| motion_blur *(mới)* | chưa đo | 96.0% | 96.0% | chưa đo | 62.5% |
| lens *(mới)* | chưa đo | 72.2% | 63.8% | chưa đo | 12.5% |
| rot90 *(mới)* | chưa đo | 51.1% | 96.7% | chưa đo | 76.0% |
| vflip *(mới)* | chưa đo | 51.5% | 96.7% | chưa đo | 76.0% |
| gray *(mới)* | chưa đo | 95.0% | 95.0% | chưa đo | 55.2% |
| hue *(mới)* | chưa đo | 60.8% | 60.3% | chưa đo | 2.1% |
| channel_swap *(mới)* | chưa đo | 52.4% | 58.3% | chưa đo | 10.4% |
| small_crop *(mới)* | chưa đo | 57.1% | 54.7% | chưa đo | 0.0% |
| overlay *(mới)* | chưa đo | 75.7% | 75.1% | chưa đo | 2.1% |
| collage *(mới)* | chưa đo | 96.3% | 96.3% | chưa đo | 68.8% |
| salt_pepper *(mới)* | chưa đo | 96.5% | 96.5% | chưa đo | 72.9% |
| vignette *(mới)* | chưa đo | 96.5% | 96.5% | chưa đo | 72.9% |
| upscale_sharpen *(mới)* | chưa đo | 96.7% | 96.7% | chưa đo | 75.0% |

Không cập nhật best.pt: tụt quá ngưỡng ở lens.

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 89.6% | 10.4% |
| MP3/AAC/Opus | 88.7% | 11.3% |
| Nhiễu nền | 85.3% | 14.7% |
| Lọc + EQ | 89.6% | 10.4% |
| Đổi tốc độ | 86.4% | 13.6% |
| Lệch thời điểm | 89.4% | 10.6% |
| Analog hole (giả lập) | 69.0% | 31.0% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 76.0% | 96.7% |
| Tái tạo SD-VAE | 6.2% | 77.9% |
| Tái tạo SD-VAE 2 lần | 4.2% | 76.2% |
| Attacker tự học | 32.3% | 92.9% |
| PGD hộp trắng (eps 4/255) | 0.0% | 37.2% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 36.4% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 0.0% | 91.0% |
| Dựng lại pha (Griffin-Lim) | 1.6% | 90.8% |
| Attacker tự học | 0.0% | 90.9% |
| PGD hộp trắng (eps 0.002) | 0.0% | 33.7% |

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
