# VisionMaster Örnek Veri Seti (`data/samples/`)

Bu dizin, VisionMaster notebook'ları ve uygulamalı projeleri için deterministik (`np.random.default_rng(42)`) olarak üretilen sentetik bilgisayarla görü (Computer Vision) test varlıklarını içerir.

> [!NOTE]
> Tüm görseller Windows Unicode dosya yollarında sorunsuz çalışması için `src.utils.save_image` (`cv2.imencode` + `.tofile`) üzerinden kaydedilmektedir.

## Üretilen Dosyalar

| Dosya / Klasör | Boyut (Y × G × K) | Açıklama | Kullanım Alanları |
| :--- | :---: | :--- | :--- |
| `color_chart.png` | `480 × 640 × 3` | Macbeth benzeri 24 renk yaması + basamaklı ve sürekli gri tonlama rampası | Beyaz dengesi, Bayer demosaicing, renk uzayları (`RGB`, `HSV`, `LAB`) |
| `shapes_scene.png` | `480 × 640 × 3` | Hafif dokulu açık/koyu zemin üzerinde keskin daireler, üçgenler, dikdörtgenler, yıldız çokgen ve düz çizgiler | Canny kenar tespiti, Harris köşe tespiti, Hough doğru/çember dönüşümleri, `ORB`/`SIFT` |
| `document_page.png` | `600 × 800 × 3` | Koyu masa zemini üzerinde perspektif eğimli, koyu başlıklı, kenarlıklı ve simüle metin/tablo bloklu beyaz sayfa | Belge Tarayıcı (4 nokta kontur tespiti ve perspektif düzeltme) |
| `road_lanes.png` | `480 × 640 × 3` | Ufuk çizgisi, gökyüzü, asfalt yol, kesikli orta şerit ve perspektif sarı/beyaz yan şerit çizgileri | Şerit Takibi (Lane Tracker), ROI maskeleme, Hough şerit tespiti |
| `checkerboard.png` | `480 × 640 × 3` | Beyaz kenar boşluklu, yüksek kontrastlı `9 × 6` kareli (`8 × 5` iç köşeli) kalibrasyon tahtası | Kamera kalibrasyonu (`cv2.findChessboardCorners`), distorsiyon analizi |
| `coins_touching.png` | `480 × 640 × 3` | Koyu zemin üzerinde birbirine temas eden/hafif örtüşen parlak madeni paralar | Otsu eşikleme, Distance Transform, Watershed segmentasyonu |
| `low_contrast_scene.png` | `480 × 640 × 3` | Piksel değerleri çoğunlukla `90–145` aralığına sıkıştırılmış düşük dinamik aralıklı soluk sahne | Histogram Eşitleme (HE) ve `CLAHE` kontrast iyileştirme |
| `noisy_stripes.png` | `480 × 640 × 3` | Periyodik diyagonal sinüzoidal girişimle bozulmuş temiz geometrik sahne | 2D DFT genlik spektrumu görselleştirme ve frekans alanı (Notch) filtreleme |
| `banana_scene.png` | `756 × 1344 × 3` | Nano Banana ile üretilmiş stüdyo aydınlatmalı kalibrasyon tahtası, 24'lü renk kartelası, geometrik cisimler ve teknik belge sahnesi | Uçtan uca CV pipeline kıyaslama ve görsel deney sahnesi |
| `panorama_left.png`, `panorama_right.png` | `400 × 520 × 3` | Zengin dokulu `400 × 800 × 3` şehir/saat kulesi sahnesinden alınan örtüşen (`[0:520]` ve hafif perspektif/parlaklık farkıyla `[280:800]`) iki kamera görüntüsü | Panorama birleştirme, `ORB`/`SIFT` anahtar nokta eşleştirme ve `RANSAC` homografi kestirimi |
| `stereo_left.png`, `stereo_right.png` | `360 × 480 × 3` | Arka plan (`d=4`), orta plan kare ve daire (`d=14`) ve ön plan nesnesi (`d=26`) içeren çok katmanlı dokulu stereo görüntü çifti | `StereoSGBM` ile çok derinlikli eşitsizlik (disparity) ve derinlik haritası çıkarımı |
| `hdr_under.png`, `hdr_mid.png`, `hdr_over.png` | `360 × 480 × 3` | Karanlık iç mekan detayları ve parlak güneşli pencere manzarası içeren 3 farklı pozlama (`0.12`, `1.0`, `6.0`) braketi | HDR birleştirme (`MergeMertens`, `MergeDebevec`) ve ton eşleme (Tone Mapping) |
| `slanted_edge.png` | `400 × 400 × 3` | `sigma=0.8` Gauss optik bulanıklığına sahip yüksek kontrastlı 5° eğimli siyah-beyaz kenar hedefi | `MTF50` (Modülasyon Transfer Fonksiyonu) ve kenar keskinliği (ESF/LSF) analizi |
| `motion_frames/frame_00.png` .. `frame_19.png` | `20 × (360 × 480 × 3)` | Sabit dokulu arka plan üzerinde hareketli turuncu-kırmızı nesne ve düzgün eğrisel yörünge izleyen mavi kalem/işaretçi | Hareket Algılayıcı (Motion Detector) ve Sanal Boyama (`virtual_painter --demo`) |

## Yeniden Üretme

Depo kök dizininden aşağıdaki komutu çalıştırarak tüm örnek dosyaları deterministik olarak yeniden oluşturabilirsiniz:

```powershell
python data/generate_samples.py
```

Kod içinden bir örnek dosyanın yolunu güvenli şekilde çözmek için:

```python
from src.utils import get_sample_path, load_image

img_path = get_sample_path("shapes_scene.png")
image = load_image(img_path)
```
