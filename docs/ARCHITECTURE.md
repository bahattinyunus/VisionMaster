# VisionMaster Sistem Mimarisi ve Modül Sözleşmeleri

**VisionMaster**, kamera fiziğinden ve sensör sinyal işleme temellerinden başlayarak derin öğrenme tabanlı bilgisayarla görü (Computer Vision) uygulamalarına kadar uzanan katmanlı bir eğitim ve mühendislik ekosistemidir.

---

## 1. Uçtan Uca Mimari Akış (`00 Camera Tech` → `05 AI Forge`)

Sistem, ham foton/sensör verisinden anlamlı görsel çıkarımlara doğru 6 aşamalı modüler bir boru hattı izler:

```mermaid
flowchart TD
    M0["00 Camera Tech (src.camera)\nPinhole, Thin Lens, Bayer/ISP, Kalibrasyon"] --> M1["01 Fundamental (src.preprocessing & src.utils)\nUnicode I/O, Renk Uzayları, CLAHE, Gama"]
    M1 --> M2["02 Filters (src.filters)\n2D Konvolüsyon, Gauss, Bilateral, 2D DFT"]
    M2 --> M3["03 Features (src.detection)\nSobel/Scharr, Canny, Harris, ORB/SIFT, Hough"]
    M3 --> M4["04 Morphology & Segmentation (src.segmentation)\nMorfoloji, Otsu/Niblack, Watershed, GrabCut"]
    M4 --> M5["05 AI Forge (src.ai_vision)\nHaar, HOG, Letterbox, DNN/YOLO + NMS"]
    M5 --> P["Projects (projects/)\ncamera_inspector, document_scanner, motion_detector,\nvirtual_painter, lane_tracker"]
```

---

## 2. Dizin Yapısı

```text
VisionMaster/
├── src/                        # Çekirdek kütüphane modülleri
│   ├── __init__.py             # Paket sürümü (__version__) ve güvenli alt-modül yükleme
│   ├── camera.py               # 00: Optik model, sensör/ISP simülasyonu ve kalibrasyon
│   ├── utils.py                # Görselleştirme, BGR/RGB dönüşümleri ve örnek veri yolları
│   ├── preprocessing.py        # 01: Unicode-güvenli yükleme, kontrast, renk ve boyutlandırma
│   ├── filters.py              # 02: Uzamsal ve frekans alanı filtreleri
│   ├── detection.py            # 03: Kenar, köşe, anahtar nokta ve geometrik şekil tespiti
│   ├── segmentation.py         # 04: Morfolojik operatörler, eşikleme ve bölütleme
│   └── ai_vision.py            # 05: Klasik dedektörler, NMS ve DNN/YOLO ön/son işleme
├── notebooks/                  # 00–05 aşamalarını kapsayan interaktif Jupyter defterleri
├── projects/                   # Uçtan uca gerçek dünya uygulama projeleri
│   ├── camera_inspector/       # Kamera optik/ISP tanı ve kalibrasyon uygulaması
│   ├── document_scanner/       # Perspektif düzeltmeli belge tarayıcı
│   ├── motion_detector/        # Arka plan çıkarımı tabanlı hareket analizi
│   ├── virtual_painter/        # Renk/maske tabanlı sanal çizim aracı
│   └── lane_tracker/           # Şerit tespiti ve izleme boru hattı
├── docs/                       # Teknik mimari ve matematiksel referans dokümantasyonu
└── tests/                      # Deterministik pytest birim, entegrasyon ve notebook testleri
```

---

## 3. Çekirdek Modül Sözleşmeleri (Module Contracts)

### 3.1 `src.camera` (00 Camera Tech)
Fiziksel görüntü oluşumunu ve kamera kalibrasyonunu modeller:
- **Optik ve Projeksiyon:** `CameraIntrinsics` (`.matrix()`, `.fov_degrees()`), `thin_lens_image_distance`, `compute_depth_of_field`, `project_points_3d`.
- **Sensör ve ISP Boru Hattı:** `simulate_bayer_mosaic`, `demosaic_bayer` (`opencv` ve `bilinear` yöntemleri), `simulate_sensor_noise`, `compute_snr_db`, `simulate_rolling_shutter`, `apply_white_balance`, `apply_gamma_encoding`, `run_isp_pipeline`.
- **Distorsiyon ve Kalibrasyon:** `simulate_lens_distortion`, `generate_synthetic_calibration_views`, `calibrate_camera_from_images`, `undistort_image`.

### 3.2 `src.utils` (Yardımcı Araçlar)
Görüntü gösterimi, kanal dönüşümü ve grafik çıktılarından sorumludur:
- `bgr_to_rgb`: OpenCV BGR düzeninden Matplotlib/PIL RGB düzenine çevirir.
- `save_image`: Unicode karakter içeren dosya yollarına güvenli şekilde görüntü yazar.
- `get_sample_path`: `data/` altındaki örnek görsellerin yolunu çözümler.
- `show_image`, `compare_images`, `plot_histogram`: Etkileşimsiz (`show=False`) ortamda `save_path` üzerinden diske grafik/görsel üretebilen görselleştirme yardımcıları.

### 3.3 `src.preprocessing` (01 Fundamental)
Ham görüntülerin ön işlenmesini sağlar:
- `load_image`: Unicode yollarda sorunsuz çalışan görüntü yükleyici.
- `to_grayscale`, `resize_image`, `compare_interpolations`.
- `convert_color_space`, `equalize_histogram`, `apply_clahe`, `apply_clahe_color`, `adjust_gamma`.

### 3.4 `src.filters` (02 Filters)
Uzamsal konvolüsyon ve frekans alanı analizini kapsar:
- **Uzamsal Çekirdekler:** `convolve2d_manual`, `gaussian_kernel_2d`.
- **Bulanıklaştırma ve Gürültü Azaltma:** `apply_box_blur`, `apply_gaussian_blur`, `apply_median_blur`, `apply_bilateral_filter`.
- **Keskinleştirme ve Frekans Alanı:** `unsharp_mask`, `compute_dft_spectrum`, `frequency_filter`.

### 3.5 `src.detection` (03 Features)
Görüntüdeki yapısal ve geometrik öznitelikleri çıkarır:
- **Gradyan ve Kenarlar:** `sobel_gradients`, `scharr_gradients`, `detect_edges_canny`.
- **Köşe ve Konturlar:** `detect_corners_harris` (hem BGR hem gri tonlu girdi destekli), `find_contours`.
- **Yerel Öznitelikler ve Eşleme:** `detect_and_describe_orb`, `detect_and_describe_sift`, `match_features`.
- **Geometrik Dönüşümler:** `detect_lines_hough`, `detect_circles_hough`.

### 3.6 `src.segmentation` (04 Morphology & Segmentation)
İkili (binary) görüntü işleme ve bölge bölütleme algoritmalarını içerir:
- **Morfolojik Operatörler:** `make_kernel`, `erode`, `dilate`, `morph_open`, `morph_close`, `morph_gradient`, `hit_or_miss`.
- **Eşikleme:** `threshold_otsu`, `threshold_adaptive`, `threshold_niblack`.
- **İleri Bölütleme:** `segment_watershed`, `segment_grabcut`.

### 3.7 `src.ai_vision` (05 AI Forge)
Klasik nesne tespiti ile modern derin öğrenme çıkarım katmanını birleştirir:
- **Klasik Dedektörler:** `detect_faces_haar`, `detect_eyes_haar`, `detect_people_hog`.
- **Çıkarım Yardımcıları ve DNN:** `apply_nms`, `letterbox_image`, `DNNDetector` (`preprocess`, `postprocess_yolo`, eksik ağırlık dosyasında `FileNotFoundError`).

---

## 4. Uygulama Projeleri (`projects/`)

| Proje | Ana Giriş Noktaları | Kapsadığı Katmanlar |
| :--- | :--- | :--- |
| `camera_inspector` | `inspect_camera_pipeline` | `00 Camera Tech` + `01` |
| `document_scanner` | `order_points`, `four_point_transform`, `scan_document` | `01` + `03` + `04` |
| `motion_detector` | `detect_motion_sequence` | `01` + `02` + `04` |
| `virtual_painter` | `VirtualPainter` | `01` + `04` |
| `lane_tracker` | `track_lanes` | `02` + `03` |

---

## 5. Çapraz Kesim Kuralları (Cross-Cutting Constraints)

1. **Unicode Yol Güvenliği (Windows):** OpenCV'nin C++ `cv2.imread()` ve `cv2.imwrite()` fonksiyonları Windows üzerinde ASCII dışı (örn. Türkçe `ğ`, `ü`, `ş`, `ı`, `ö`, `ç`) dosya yollarında sessizce başarısız olabilir. Bu nedenle dosya okuma işlemleri `np.fromfile` + `cv2.imdecode`, yazma işlemleri ise `cv2.imencode` + `Path.write_bytes` desenleriyle (`load_image` ve `save_image`) gerçekleştirilir.
2. **Deterministik Test Güvencesi:** Tüm testler `tests/` altında dış internet bağlantısına veya büyük ikili veri setlerine bağımlı olmadan sentetik görüntüler ve `tmp_path` üzerinde koşar.
3. **Etkileşimsiz Çalışma:** Görselleştirme fonksiyonları `show=False` ve `save_path` parametreleriyle başsız (headless) test ve CI ortamlarında pencere açmadan çalışır.
