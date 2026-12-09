# VisionMaster v3.0 Sistem Mimarisi ve Modül Sözleşmeleri

**VisionMaster v3.0**, kamera fiziği ve sensör sinyal işleme temellerinden başlayarak uzamsal/frekans filtreleme, öznitelik ve 3B epipolar geometri, optik akış/Kalman izleme, görüntü kalite metrikleri ve derin öğrenme çıkarımına kadar uzanan katmanlı bir bilgisayarla görü (Computer Vision) eğitim ve mühendislik ekosistemidir.

---

## 1. Uçtan Uca Mimari Akış (`00 Camera Tech` → `07 Metrics & Evaluation`)

Sistem, ham foton/sensör verisinden 3B sahne çıkarımı, nesne izleme ve nicel kalite değerlendirmesine doğru 8 aşamalı (`00`–`07`) modüler bir boru hattı izler:

```mermaid
flowchart TD
    M0["00 Camera Tech (src.camera)\nPinhole, Bayer/ISP, HDR, MTF50, Wiener, Kalibrasyon"] --> M1["01 Fundamental (src.preprocessing & src.utils)\nUnicode I/O, Renk Uzayları, CLAHE, Gama"]
    M1 --> M2["02 Filters (src.filters)\nKonvolüsyon, Gabor, Piramitler, 2D DFT & Notch"]
    M2 --> M3["03 Features (src.detection)\nSobel/Canny, Harris/Shi-Tomasi, ORB/SIFT, Hough, Hu Moment"]
    M3 --> M4["04 Morphology & Segmentation (src.segmentation)\nMorfoloji, Otsu/Niblack, Watershed, GrabCut"]
    M4 --> M5["05 AI Forge (src.ai_vision)\nHaar, HOG, Letterbox, DNN/YOLO + NMS"]
    M3 --> M6["06 3D Vision & Tracking (src.geometry3d & src.tracking)\nHomografi, F/E, Stereo SGBM, PnP, Farneback, LK, Kalman, IoU"]
    M5 --> M7["07 Metrics & Evaluation (src.metrics)\nMSE, PSNR, SSIM, Laplacian Blur, Mask IoU/Dice, AP, 2D DCT"]
    M6 --> M7
    M7 --> P["8 Elite Projects (projects/) + CLI + Benchmarks\ncamera_inspector, document_scanner, motion_detector, virtual_painter,\nlane_tracker, panorama_stitcher, stereo_depth_estimator, optical_flow_tracker"]
```

---

## 2. Dizin Yapısı

```text
VisionMaster/
├── src/                                # Çekirdek kütüphane modülleri (v3.0.0)
│   ├── __init__.py                     # Sürüm (__version__ = "3.0.0") ve tembel alt-modül yükleyici
│   ├── camera.py                       # 00: Optik, Bayer/ISP, HDR, MTF50, Wiener, kalibrasyon
│   ├── utils.py                        # Görselleştirme, BGR/RGB dönüşümleri ve örnek veri yolları
│   ├── preprocessing.py                # 01: Unicode-güvenli yükleme, kontrast, renk ve boyutlandırma
│   ├── filters.py                      # 02: Uzamsal çekirdekler, Gabor, piramitler, 2D DFT & Notch
│   ├── detection.py                    # 03: Kenar, Harris/Shi-Tomasi, ORB/SIFT, Hough, şablon & moment
│   ├── segmentation.py                 # 04: Morfolojik operatörler, eşikleme ve bölütleme
│   ├── ai_vision.py                    # 05: Klasik dedektörler, NMS ve DNN/YOLO ön/son işleme
│   ├── geometry3d.py                   # 06: Homografi, panorama, F/E matrisleri, Stereo & PnP
│   ├── tracking.py                     # 06/07: Farneback, Lucas-Kanade, KalmanTracker2D, SimpleIoUTracker
│   └── metrics.py                      # 07: MSE, PSNR, SSIM, blur skoru, Mask IoU/Dice, AP, 8x8 DCT
├── notebooks/                          # 00–07 aşamalarını kapsayan interaktif Jupyter defterleri
│   ├── 00_camera_technology/           # Optik, Bayer/ISP, distorsiyon, HDR/MTF/Wiener
│   ├── 01_fundamentals/                # Görüntü temelleri, renk uzayları, histogram
│   ├── 02_filters/                     # Uzamsal filtreleme, DFT, Gabor/Notch/piramitler
│   ├── 03_features/                    # Kenar/köşe, anahtar nokta, Hough, şablon/moment
│   ├── 04_morphology/                  # İkili morfoloji, Otsu/Niblack, Watershed/GrabCut
│   ├── 05_ai_integration/              # Haar/HOG, OpenCV DNN & YOLO
│   ├── 06_3d_vision_and_tracking/      # Homografi, epipolar geometri, stereo derinlik, optik akış
│   └── 07_metrics_and_evaluation/      # PSNR/SSIM, 8x8 DCT, bölütleme/tespit değerlendirmesi
├── projects/                           # 8 adet uçtan uca uygulama projesi (--demo ve canlı mod)
│   ├── camera_inspector/               # 1. Kamera optik/ISP tanı ve kalibrasyon
│   ├── document_scanner/               # 2. Perspektif düzeltmeli belge tarayıcı
│   ├── motion_detector/                # 3. Arka plan çıkarımı tabanlı hareket analizi
│   ├── virtual_painter/                # 4. Renk/maske tabanlı sanal çizim aracı
│   ├── lane_tracker/                   # 5. Şerit tespiti ve izleme boru hattı
│   ├── panorama_stitcher/              # 6. ORB/SIFT + RANSAC homografi panorama birleştirici
│   ├── stereo_depth_estimator/         # 7. StereoSGBM disparite ve metrik derinlik kestirimi
│   └── optical_flow_tracker/           # 8. Farneback + Lucas-Kanade + Kalman hareket izleyici
├── benchmarks/                         # Deterministik 480x640 boru hattı performans kıyaslamaları
│   └── run_benchmarks.py               # Medyan/min/max gecikme ve PSNR/istatistik raporu
├── .github/workflows/ci.yml            # GitHub Actions CI (Python 3.11 & 3.12, pytest, CLI)
├── visionmaster_cli.py                 # Birleşik komut satırı arayüzü (info, list-*, run-*, benchmark)
├── docs/                               # Teknik mimari, modül rehberleri ve matematiksel referans
└── tests/                              # Deterministik pytest birim, entegrasyon ve notebook testleri
```

---

## 3. Çekirdek Modül Sözleşmeleri (Module Contracts)

### 3.1 `src.camera` (00 Camera Tech)
Fiziksel görüntü oluşumunu, sensör bozulmalarını, optik keskinliği ve kalibrasyonu modeller:
- **Optik ve Projeksiyon:** `CameraIntrinsics` (`.matrix()`, `.fov_degrees()`), `thin_lens_image_distance`, `compute_depth_of_field`, `project_points_3d`.
- **Sensör ve ISP Boru Hattı:** `simulate_bayer_mosaic`, `demosaic_bayer`, `simulate_sensor_noise`, `compute_snr_db`, `simulate_rolling_shutter`, `apply_white_balance`, `apply_gamma_encoding`, `run_isp_pipeline`.
- **Distorsiyon ve Kalibrasyon:** `simulate_lens_distortion`, `generate_synthetic_calibration_views`, `calibrate_camera_from_images`, `undistort_image`.
- **İleri Optik, HDR ve Restorasyon (v3.0):** `simulate_vignetting`, `correct_flat_field`, `simulate_chromatic_aberration`, `compute_mtf_slanted_edge`, `fuse_hdr_mertens`, `tone_map_reinhard`, `simulate_motion_blur`, `wiener_deconvolution`.

### 3.2 `src.utils` ve `src.preprocessing` (01 Fundamental)
Unicode-güvenli G/Ç ve ham görüntü ön işleme katmanıdır:
- `src.utils`: `bgr_to_rgb`, `save_image`, `get_sample_path`, `show_image`, `compare_images`, `plot_histogram`.
- `src.preprocessing`: `load_image`, `to_grayscale`, `resize_image`, `compare_interpolations`, `convert_color_space`, `equalize_histogram`, `apply_clahe`, `apply_clahe_color`, `adjust_gamma`.

### 3.3 `src.filters` (02 Filters)
Uzamsal, çoklu-ölçekli ve frekans alanı filtrelemesini kapsar:
- **Uzamsal ve Bulanıklaştırma:** `convolve2d_manual`, `gaussian_kernel_2d`, `apply_box_blur`, `apply_gaussian_blur`, `apply_median_blur`, `apply_bilateral_filter`.
- **Keskinleştirme, Doku ve Piramitler:** `unsharp_mask`, `apply_laplacian_sharpen`, `gabor_filter_bank`, `build_gaussian_pyramid`, `build_laplacian_pyramid`.
- **Frekans Alanı:** `compute_dft_spectrum`, `frequency_filter`, `notch_reject_filter`.

### 3.4 `src.detection` (03 Features)
Yapısal, yerel ve şekil tabanlı öznitelikleri çıkarır:
- **Gradyan ve Kenarlar:** `sobel_gradients`, `scharr_gradients`, `detect_edges_canny`.
- **Köşeler ve Konturlar:** `detect_corners_harris`, `detect_corners_shi_tomasi`, `find_contours`, `describe_contour_moments`.
- **Yerel Öznitelikler, Eşleme ve Şekiller:** `detect_and_describe_orb`, `detect_and_describe_sift`, `match_features`, `estimate_homography_ransac`, `match_template_normalized`, `detect_lines_hough`, `detect_circles_hough`.

### 3.5 `src.segmentation` (04 Morphology & Segmentation)
İkili (binary) morfoloji ve bölütleme algoritmalarını içerir:
- `make_kernel`, `erode`, `dilate`, `morph_open`, `morph_close`, `morph_gradient`, `hit_or_miss`.
- `threshold_otsu`, `threshold_adaptive`, `threshold_niblack`, `segment_watershed`, `segment_grabcut`.

### 3.6 `src.ai_vision` (05 AI Forge)
Klasik nesne tespiti ve DNN/YOLO çıkarım boru hattını birleştirir:
- `detect_faces_haar`, `detect_eyes_haar`, `detect_people_hog`.
- `apply_nms`, `letterbox_image`, `DNNDetector` (`preprocess`, `postprocess_yolo`).

### 3.7 `src.geometry3d` ve `src.tracking` (06 3D Vision & Tracking)
Çoklu görünüm 3B geometri ve zamansal hareket izleme katmanıdır:
- **`src.geometry3d`:** `compute_homography`, `warp_and_stitch_pair`, `estimate_fundamental_matrix`, `estimate_essential_matrix`, `compute_stereo_disparity`, `disparity_to_depth`, `solve_object_pose_pnp`, `draw_pose_axes`.
- **`src.tracking`:** `compute_optical_flow_farneback`, `visualize_optical_flow_hsv`, `track_points_lucas_kanade`, `KalmanTracker2D` (`predict`, `update`, `state`), `compute_box_iou`, `SimpleIoUTracker` (`update`).

### 3.8 `src.metrics` (07 Metrics & Evaluation)
Görüntü kalitesi, odak keskinliği, sıkıştırma ve görev başarım metriklerini sağlar:
- **Kalite ve Odak:** `compute_mse`, `compute_psnr`, `compute_ssim`, `compute_blur_score_laplacian`.
- **Görev Değerlendirme:** `compute_mask_iou_and_dice`, `compute_average_precision`.
- **Sıkıştırma:** `block_dct_compress` (8×8 blok 2B DCT kuantizasyonu ve PSNR/SSIM analizi).

---

## 4. Uygulama Projeleri (`projects/`)

| Proje | Ana Giriş Noktaları | Kapsadığı Katmanlar |
| :--- | :--- | :--- |
| `camera_inspector` | `inspect_camera_pipeline` | `00 Camera Tech` + `01` |
| `document_scanner` | `order_points`, `four_point_transform`, `scan_document` | `01` + `03` + `04` |
| `motion_detector` | `detect_motion_sequence` | `01` + `02` + `04` |
| `virtual_painter` | `VirtualPainter` | `01` + `04` |
| `lane_tracker` | `track_lanes` | `02` + `03` |
| `panorama_stitcher` | `stitch_panorama`, `generate_synthetic_panorama_pair` | `03` + `06 (geometry3d)` |
| `stereo_depth_estimator` | `estimate_stereo_depth`, `generate_synthetic_stereo_pair` | `06 (geometry3d)` |
| `optical_flow_tracker` | `analyze_optical_flow_sequence`, `generate_synthetic_optical_flow_sequence` | `06/07 (tracking)` |

---

## 5. CLI, Kıyaslama ve Sürekli Entegrasyon (CI)

- **Birleşik CLI (`visionmaster_cli.py`):** `info`, `list-modules`, `list-projects`, `generate-data`, `run-demo <proje>`, `run-all-demos --output-dir <dizin>` ve `benchmark` alt komutlarını sunar.
- **Kıyaslama Paketi (`benchmarks/run_benchmarks.py`):** 480×640 deterministik sentetik sahneler üzerinde Bayer demosaicing, uzamsal/frekans filtreleri, ORB/SIFT, eşikleme, Stereo SGBM, Farneback optik akış ve 8×8 DCT sıkıştırma sürelerini (1 warmup + 5 ölçüm medyanı) Markdown raporuna döker.
- **GitHub Actions CI (`.github/workflows/ci.yml`):** `main` dalındaki her `push` ve `pull_request` üzerinde Python `3.11` ve `3.12` matrisinde başsız OpenCV (`opencv-python-headless`) kurar, örnek verileri üretir, `MPLBACKEND=Agg pytest -v` testlerini ve `python visionmaster_cli.py info` doğrulamasını çalıştırır.

---

## 6. Çapraz Kesim Kuralları (Cross-Cutting Constraints)

1. **Unicode Yol Güvenliği (Windows):** OpenCV'nin `cv2.imread()` ve `cv2.imwrite()` fonksiyonları Windows üzerinde ASCII dışı (örn. Türkçe `ğ`, `ü`, `ş`, `ı`, `ö`, `ç`) dosya yollarında sessizce başarısız olabilir. Tüm dosya okuma/yazma işlemleri `np.fromfile` + `cv2.imdecode` ve `cv2.imencode` + `.tofile` (`load_image` / `save_image`) üzerinden yapılır.
2. **Deterministik Test Güvencesi:** Tüm testler `tests/` altında dış internet bağlantısına veya büyük ikili veri setlerine bağımlı olmadan sentetik görüntüler ve `tmp_path` üzerinde koşar.
3. **Etkileşimsiz Çalışma:** Görselleştirme fonksiyonları ve projelerin `--demo` modları `MPLBACKEND=Agg` / `show=False` ile başsız (headless) test ve CI ortamlarında pencere açmadan çalışır.
