<div align="center">

![VisionMaster Banner](docs/assets/banner.png)

# 👁️ VISIONMASTER v3.0: THE ELITE COMPUTER VISION HUB
### *Kamerayı Bilmeden Görüntü İşleme Yapma — Fotonlardan 3D Uzaya ve Yapay Zekaya Uçtan Uca Bilgisayarlı Görü*

[![VisionMaster CI](https://github.com/bahattinyunus/VisionMaster/actions/workflows/ci.yml/badge.svg)](https://github.com/bahattinyunus/VisionMaster/actions/workflows/ci.yml)
[![Version: 3.0](https://img.shields.io/badge/Version-3.0.0-00d4ff.svg?style=for-the-badge)](visionmaster_cli.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?style=for-the-badge)](https://www.python.org/)
[![OpenCV: 4.8+](https://img.shields.io/badge/OpenCV-4.8%2B-orange.svg?style=for-the-badge)](https://opencv.org/)

---

**VisionMaster v3.0**; kamera optiği, CMOS sensör fiziği, ISP ve ileri optik kalibrasyondan başlayıp klasik sinyal işleme, öznitelik geometrisi, morfoloji, yapay zeka (`Haar`/`HOG`/`YOLO`), **3D stereo derinlik**, **optik akış / Kalman takibi** ve **kalite/sıkıştırma metriklerine** kadar uzanan **8 modüllü, 19 notebooklu, 8 çalışır projeli** uçtan uca bir mühendislik ekosistemidir.

</div>

---

## ⚡ Command Center: 8 Modüllü Müfredat Mimarisi

Bir pikselin ne olduğunu anlamadan önce **o pikselin lensten geçip CMOS sensörde nasıl doğduğunu** öğreniyoruz. Müfredat `Modül 00: Kamera Teknolojisi` ile başlar ve `Modül 07: Kalite Metrikleri & Sıkıştırma` ile üretime hazır hale gelir.

<div align="center">

![VisionMaster Curriculum Roadmap](docs/assets/cv_roadmap.png)

</div>

### 🛠️ Uçtan Uca İşlem Hattı (Pipeline)

```mermaid
graph TD
    Z["00 Camera & Optics (Lens, Bayer, CMOS, ISP, HDR, MTF50)"] --> A["Calibrated RGB Frame"]
    A --> B["01 Fundamentals (RGB/HSV/LAB, CLAHE, Gamma LUT)"]
    B --> C["02 Filters & DFT (Convolution, Gabor, Bilateral, Notch)"]
    C --> D["03 Features (Sobel, Canny, Shi-Tomasi, ORB/SIFT, Hough)"]
    D --> E["04 Morphology (Open/Close, Niblack, Watershed, GrabCut)"]
    E --> F["05 AI Forge (Haar, HOG+SVM, OpenCV DNN / YOLO + NMS)"]
    F --> G["06 3D Vision & Tracking (Homography, Stereo SGBM, PnP, Optical Flow, Kalman)"]
    G --> H["07 Metrics & Compression (MSE, PSNR, SSIM, IoU/Dice, mAP, 8x8 DCT)"]
    H --> I["8 Production-Ready CV Projects + Benchmarks"]

    style Z fill:#0d1117,stroke:#f59e0b,color:#fff
    style A fill:#1a1a1a,stroke:#00d4ff,color:#fff
    style G fill:#0d1117,stroke:#10b981,color:#fff
    style I fill:#00d4ff,stroke:#fff,color:#0d1117
```

---

## 📸 Görsel Mühendislik Laboratuvarı

<div align="center">

![Camera and ISP Pipeline](docs/assets/camera_pipeline.png)

*Modül 00: Çok elemanlı lens, Bayer RGGB CFA, CMOS sensör ve RAW → RGB ISP boru hattı*

![Optics, Pinhole and Lens Distortion](docs/assets/optics_pinhole.png)

*Modül 00: İğne deliği (Pinhole) projeksiyonu ve Barrel ($k_1 < 0$) vs Pincushion ($k_1 > 0$) radyal distorsiyon*

![Advanced Camera Lab: HDR, MTF50 & Aberrations](docs/assets/hdr_mtf_camera_lab.png)

*Modül 00 İleri Fizik: Çoklu pozlama HDR Mertens/Reinhard, Eğik Kenar MTF50 keskinlik analizi, Vinyet ve Kromatik Sapma*

![Stereo Vision and Epipolar Geometry](docs/assets/stereo_epipolar_3d.png)

*Modül 06: Stereo görüş, epipolar geometri, disparite ($d = x_L - x_R$) ve metrik derinlik üçgenlemesi ($Z = fB/d$)*

![Optical Flow and Kalman Tracking](docs/assets/optical_flow_kalman.png)

*Modül 06: Farneback yoğun optik akış HSV renk tekeri ve Kalman Filtresi Tahmin–Ölçüm–Güncelleme döngüsü*

![CV Quality and Evaluation Metrics](docs/assets/cv_metrics_eval.png)

*Modül 07: Yapısal benzerlik (SSIM), kesişim/birleşim (IoU/Dice) ve Precision–Recall / mAP değerlendirmesi*

</div>

---

## 📂 Sistem Mimarisi: 8 Modül, 19 Notebook & 10 Çekirdek Kütüphane

| Modül | Odak Alanı | Çekirdek Kod | Ders Kitabı | Notebooklar |
| :--- | :--- | :--- | :--- | :--- |
| **00 Camera Tech** | Optik, Pinhole, CMOS/CCD, Bayer, ISO/SNR, ISP, Kalibrasyon, HDR, MTF50, Wiener | [`src/camera.py`](src/camera.py) | [`00_camera_technology.md`](docs/00_camera_technology.md) | [`01_optics_and_pinhole.ipynb`](notebooks/00_camera_technology/01_optics_and_pinhole.ipynb) • [`02_sensors_bayer_and_isp.ipynb`](notebooks/00_camera_technology/02_sensors_bayer_and_isp.ipynb) • [`03_distortion_and_calibration.ipynb`](notebooks/00_camera_technology/03_distortion_and_calibration.ipynb) • [`04_hdr_mtf_and_optical_aberrations.ipynb`](notebooks/00_camera_technology/04_hdr_mtf_and_optical_aberrations.ipynb) |
| **01 Fundamental** | Matris Temsili, Renk Uzayları, İnterpolasyon, CLAHE, Gamma LUT | [`src/preprocessing.py`](src/preprocessing.py) | [`01_fundamentals.md`](docs/01_fundamentals.md) | [`01_image_basics.ipynb`](notebooks/01_fundamentals/01_image_basics.ipynb) • [`02_color_spaces_and_histograms.ipynb`](notebooks/01_fundamentals/02_color_spaces_and_histograms.ipynb) |
| **02 Filters** | 2D Konvolüsyon, Bilateral, Gabor, Piramitler, DFT, Notch | [`src/filters.py`](src/filters.py) | [`02_filters_and_frequency.md`](docs/02_filters_and_frequency.md) | [`01_spatial_filtering.ipynb`](notebooks/02_filters/01_spatial_filtering.ipynb) • [`02_frequency_domain_dft.ipynb`](notebooks/02_filters/02_frequency_domain_dft.ipynb) |
| **03 Features** | Sobel/Scharr, Canny, Harris/Shi-Tomasi, ORB/SIFT, Hough, Şablon Eşleme | [`src/detection.py`](src/detection.py) | [`03_features_and_geometry.md`](docs/03_features_and_geometry.md) | [`01_edges_and_corners.ipynb`](notebooks/03_features/01_edges_and_corners.ipynb) • [`02_keypoints_and_hough.ipynb`](notebooks/03_features/02_keypoints_and_hough.ipynb) |
| **04 Morphology** | Erozyon/Genişleme, Hit-or-Miss, Otsu/Niblack, Watershed, GrabCut | [`src/segmentation.py`](src/segmentation.py) | [`04_morphology_and_segmentation.md`](docs/04_morphology_and_segmentation.md) | [`01_binary_morphology.ipynb`](notebooks/04_morphology/01_binary_morphology.ipynb) • [`02_thresholding_and_segmentation.ipynb`](notebooks/04_morphology/02_thresholding_and_segmentation.ipynb) |
| **05 AI Forge** | Haar Cascades, HOG+SVM, Letterbox, `cv2.dnn` & YOLO Postprocess + NMS | [`src/ai_vision.py`](src/ai_vision.py) | [`05_ai_integration.md`](docs/05_ai_integration.md) | [`01_haar_and_hog.ipynb`](notebooks/05_ai_integration/01_haar_and_hog.ipynb) • [`02_opencv_dnn_and_yolo.ipynb`](notebooks/05_ai_integration/02_opencv_dnn_and_yolo.ipynb) |
| **06 3D & Tracking** | Homografi, Panorama, Temel/Esas Matris, Stereo SGBM, PnP, Farneback, LK, Kalman, IoU Tracker | [`src/geometry3d.py`](src/geometry3d.py) • [`src/tracking.py`](src/tracking.py) | [`06_3d_vision_and_tracking.md`](docs/06_3d_vision_and_tracking.md) | [`01_homography_and_panorama.ipynb`](notebooks/06_3d_vision_and_tracking/01_homography_and_panorama.ipynb) • [`02_stereo_depth_and_pnp_pose.ipynb`](notebooks/06_3d_vision_and_tracking/02_stereo_depth_and_pnp_pose.ipynb) • [`03_optical_flow_and_kalman_tracking.ipynb`](notebooks/06_3d_vision_and_tracking/03_optical_flow_and_kalman_tracking.ipynb) |
| **07 Metrics & DCT** | MSE, PSNR, SSIM, Laplacian Blur, IoU/Dice, PR/AP/mAP, 8×8 Blok DCT JPEG | [`src/metrics.py`](src/metrics.py) | [`07_metrics_and_evaluation.md`](docs/07_metrics_and_evaluation.md) | [`01_image_quality_psnr_ssim_dct.ipynb`](notebooks/07_metrics_and_evaluation/01_image_quality_psnr_ssim_dct.ipynb) • [`02_detection_segmentation_metrics_map.ipynb`](notebooks/07_metrics_and_evaluation/02_detection_segmentation_metrics_map.ipynb) |

### 📚 Mühendislik Bilgi Bankası (`docs/`)
- [Sistem Mimarisi & Unicode I/O Kuralları (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)
- [KaTeX Matematik Referansı (`docs/MATH_REFERENCE.md`)](docs/MATH_REFERENCE.md)
- [100+ Terimlik Bilgisayarlı Görü Sözlüğü (`docs/GLOSSARY.md`)](docs/GLOSSARY.md)
- [42 Mülakat Sorusu & Teknik Cevaplar (`docs/INTERVIEW_QUESTIONS.md`)](docs/INTERVIEW_QUESTIONS.md)
- [Sentetik Benchmark & Örnek Veri Seti Kataloğu (`data/README.md`)](data/README.md) — Nano Banana benchmark sahnesi [`data/samples/banana_scene.png`](data/samples/banana_scene.png) dahil.

---

## 🏆 8 Çalıştırılabilir Elite Proje

Tüm projeler hem bağımsız `--demo` (sentetik test / başsız kayıt) modunu hem de gerçek veri (`--input` / `--camera`) modlarını destekler:

| # | Proje | Pipeline Özeti | Hızlı Demo Komutu |
| :-: | :--- | :--- | :--- |
| 1 | **Camera Pipeline Inspector** | Bayer RGGB + ISO gürültü + ISP onarım + lens distorsiyonu 2×2 | `python projects/camera_inspector/inspector.py --demo --output out_cam.png` |
| 2 | **Document Scanner** | 4 noktalı kontur tespiti + perspektif düzeltme + adaptif tarama | `python projects/document_scanner/scanner.py --demo --output out_doc.png` |
| 3 | **Motion Detector** | Arka plan farkı + morfolojik temizlik + hareketli hedef kutulama | `python projects/motion_detector/detector.py --demo --output out_motion.png` |
| 4 | **Virtual Painter** | HSV renk maskesi ile sanal kalem ucu takibi ve tuval çizimi | `python projects/virtual_painter/painter.py --demo --output out_paint.png` |
| 5 | **Autonomous Lane Tracker** | Trapezoidal ROI + Canny + Hough şerit ayrıştırma ve koridor | `python projects/lane_tracker/lane_tracker.py --demo --output out_lane.png` |
| 6 | **Panorama Stitcher** | ORB/SIFT + Lowe oranı + RANSAC Homografi + feather blending | `python projects/panorama_stitcher/stitcher.py --demo --output out_pano.png` |
| 7 | **Stereo Depth Estimator** | StereoSGBM disparite + $Z = fB/d$ metrik derinlik haritası | `python projects/stereo_depth_estimator/depth_estimator.py --demo --output out_depth.png` |
| 8 | **Optical Flow & Kalman Tracker** | Farneback HSV akışı + Lucas-Kanade + Kalman durum kestirimi | `python projects/optical_flow_tracker/flow_tracker.py --demo --output out_flow.png` |

---

## 🚀 Hızlı Başlangıç, CLI, Benchmark ve Test

```powershell
# 1. Ortamı Hazırla
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

# 2. Ortam ve Repo Durumunu İncele (Birleşik CLI)
python visionmaster_cli.py info
python visionmaster_cli.py list-modules
python visionmaster_cli.py list-projects

# 3. Örnek Sentetik Veri Setini Üret (data/samples/)
python visionmaster_cli.py generate-data

# 4. Tüm 8 Projenin Demo Çıktılarını Tek Komutla Üret
python visionmaster_cli.py run-all-demos --output-dir demo_outputs

# 5. Performans & Kalite Benchmark Raporunu Çalıştır
python visionmaster_cli.py benchmark --output benchmarks/latest_report.md

# 6. Tüm Birim, Proje, CLI ve Notebook Testlerini Çalıştır
$env:MPLBACKEND="Agg"
pytest -v
```

---

<div align="center">

### 🌐 Katkı ve Lisans
Gelişim sürecini takip etmek ve katkıda bulunmak için issue açabilir veya pull request gönderebilirsiniz.

**"Mastering the Vision, From Photons to 3D Intelligence."**

---

© 2025–2026 VisionMaster Hub • [MIT Lisansı](LICENSE) altında yayınlanmıştır.


</div>

---

<!-- ARAT-DYNAMICS-BRAND -->
<div align="center">

<h3>👁️ VISIONMASTER v3.0: THE ELITE COMPUTER VISION HUB — YAPAY ZEKA</h3>

<p>
  <i>Akıllı sistemler, veri ve geleceğin teknolojileri için geliştirilen öncü çalışma.</i>
</p>

<p>
  <a href="https://github.com/ARAT-DYNAMICS">
    <img src="https://img.shields.io/badge/ARAT_DYNAMICS-ENGINEERING-0B1F3A?style=for-the-badge" alt="Arat Dynamics Engineering" />
  </a>
  <a href="https://github.com/bahattinyunus/VisionMaster#readme">
    <img src="https://img.shields.io/badge/PROJECT%20FOCUS-YAPAY%20ZEKA-C8102E?style=for-the-badge" alt="PROJECT FOCUS: YAPAY ZEKA" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/OPEN_SOURCE-ARAT_DYNAMICS-1E293B?style=for-the-badge" alt="Open source by Arat Dynamics" />
  </a>
</p>

<p>
  <strong>Building What Comes Next</strong><br/>
  <sub>Tasarım &amp; Mühendislik: <a href="https://github.com/ARAT-DYNAMICS"><strong>Arat Dynamics</strong></a> &nbsp;·&nbsp; <a href="https://github.com/bahattinyunus"><strong>Bahattin Yunus ÇETİN</strong></a></sub>
</p>

<p>
  <sub><a href="https://github.com/bahattinyunus/VisionMaster#readme">↑ Başa Dön</a></sub>
</p>

</div>
<!-- /ARAT-DYNAMICS-BRAND -->
