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
[![Showcase](https://github.com/Vinygamer124/invisible-wm/blob/media/preview.gif?raw=true&t=1798168922)](https://github.com/Vinygamer124/invisible-wm/releases/download/showcase/showcase.mp4)

▶ Bấm vào ảnh để tải video đầy đủ có âm thanh.
<!--/SHOWCASE-->

<!--REPORT-->
## Báo cáo vòng 1 (2026-12-25 02:44 UTC)
Trạng thái: **đang huấn luyện** · cường độ tấn công ảnh 0.00, âm thanh 0.00 · đạt 4/7 mục tiêu
BER = 1 − Bit Accuracy. 50% nghĩa là đoán mò.

### Chất lượng ảnh
| Chỉ số | Giá trị |
|---|---|
| PSNR | 42.4859 |
| SSIM | 0.9971 |
| MS-SSIM | 0.9985 |
| LPIPS | 0.0015 |
| DISTS | 0.0097 |

### Chất lượng âm thanh
| Chỉ số | Giá trị |
|---|---|
| SNR | 14.863 |
| SI-SDR | 16.329 |
| LSD | 1.588 |
| PESQ | 4.496 |
| STOI | 0.993 |

### Trước / sau (cùng ảnh, cùng seed)
| Chỉ số | Trước | Sau |
|---|---|---|
| PSNR | nan | 42.4850 |
| SSIM | nan | 0.9971 |
| LPIPS | nan | 0.0015 |

| Tấn công | Bit acc trước | Bit acc sau | Bit acc (chọn hướng) sau | Đọc đúng ID trước | Đọc đúng ID sau |
|---|---|---|---|---|---|
| Không tấn công | chưa đo | 50.4% | 47.4% | chưa đo | 0.0% |
| JPEG/WebP | chưa đo | 50.2% | 47.5% | chưa đo | 0.0% |
| H264/H265 | chưa đo | 50.5% | 47.5% | chưa đo | 0.0% |
| Xoay+crop | chưa đo | 49.7% | 48.6% | chưa đo | 0.0% |
| Phối cảnh | chưa đo | 50.4% | 48.1% | chưa đo | 0.0% |
| Thu nhỏ | chưa đo | 50.4% | 47.5% | chưa đo | 0.0% |
| Mờ | chưa đo | 52.0% | 49.3% | chưa đo | 0.0% |
| Nhiễu | chưa đo | 50.6% | 47.3% | chưa đo | 0.0% |
| Màu | chưa đo | 49.9% | 47.4% | chưa đo | 0.0% |
| Che vùng | chưa đo | 50.0% | 47.0% | chưa đo | 0.0% |
| Chụp màn hình (chuỗi) | chưa đo | 50.8% | 48.2% | chưa đo | 0.0% |
| motion_blur *(mới)* | chưa đo | 50.1% | 48.0% | chưa đo | 0.0% |
| lens *(mới)* | chưa đo | 49.9% | 47.5% | chưa đo | 0.0% |
| rot90 *(mới)* | chưa đo | 51.0% | 47.4% | chưa đo | 0.0% |
| vflip *(mới)* | chưa đo | 50.6% | 47.4% | chưa đo | 0.0% |
| gray *(mới)* | chưa đo | 50.5% | 47.2% | chưa đo | 0.0% |
| hue *(mới)* | chưa đo | 50.7% | 47.5% | chưa đo | 0.0% |
| channel_swap *(mới)* | chưa đo | 50.5% | 47.5% | chưa đo | 0.0% |
| small_crop *(mới)* | chưa đo | 50.4% | 48.0% | chưa đo | 0.0% |
| overlay *(mới)* | chưa đo | 47.4% | 45.7% | chưa đo | 0.0% |
| collage *(mới)* | chưa đo | 50.5% | 47.7% | chưa đo | 0.0% |
| salt_pepper *(mới)* | chưa đo | 50.4% | 47.8% | chưa đo | 0.0% |
| vignette *(mới)* | chưa đo | 50.8% | 48.4% | chưa đo | 0.0% |
| upscale_sharpen *(mới)* | chưa đo | 50.6% | 47.5% | chưa đo | 0.0% |

### Độ bền âm thanh
| Tấn công | Bit Accuracy | BER |
|---|---|---|
| Không tấn công | 63.9% | 36.1% |
| MP3/AAC/Opus | 63.5% | 36.5% |
| Nhiễu nền | 63.2% | 36.8% |
| Lọc + EQ | 60.9% | 39.1% |
| Đổi tốc độ | 63.6% | 36.4% |
| Lệch thời điểm | 64.0% | 36.0% |
| Analog hole (giả lập) | 60.2% | 39.8% |

### Kiểm tra giữ lại: ảnh (không dùng khi train)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 0.0% | 50.4% |
| Tái tạo SD-VAE | 0.0% | 50.3% |
| Tái tạo SD-VAE 2 lần | 0.0% | 50.1% |
| Attacker tự học | 0.0% | 50.5% |
| PGD hộp trắng (eps 4/255) | 0.0% | 47.8% |

Báo nhầm trên ảnh sạch: 0/9600 lượt (96 ảnh × 100 key).
Giả mạo bằng cách chép thuỷ vân sang ảnh khác: 0.0% thành công (càng thấp càng tốt).

### Kiểm tra giữ lại: âm thanh (đoạn 1 giây)
| Tấn công | Đọc đúng ID | Bit Accuracy |
|---|---|---|
| Không tấn công | 0.0% | 58.7% |
| Dựng lại pha (Griffin-Lim) | 0.0% | 58.5% |
| Attacker tự học | 0.0% | 58.8% |
| PGD hộp trắng (eps 0.002) | 0.0% | 39.4% |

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
