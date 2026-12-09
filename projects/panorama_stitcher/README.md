# 🌄 Panorama Stitcher (`panorama_stitcher`)

Örtüşen iki farklı kamera görüntüsünden anahtar nokta çıkarımı (**ORB** veya **SIFT**), **Lowe Oran Testi**, **RANSAC Homografi** kestirimi ve mesafe tabanlı yumuşak harmanlama (**Feather Blending**) kullanarak kesintisiz geniş açılı panorama üreten modüler araçtır.

---

## 🧠 Teorik Arka Plan

1. **Özellik Çıkarımı (ORB / SIFT):**
   - **ORB (Oriented FAST and Rotated BRIEF):** Hızlı, ikili tanımlayıcılar üretir ve **Hamming mesafesi** ile eşleştirilir.
   - **SIFT (Scale-Invariant Feature Transform):** Ölçek ve dönme değişmezliği yüksek kayan nokta tanımlayıcıları üretir; **Öklid ($L_2$) mesafesi** ile eşleştirilir.
2. **Lowe Oran Testi ve RANSAC Homografi:**
   En yakın iki komşu eşleşmesi arasındaki mesafe oranı ($d_1 < 0.75 \, d_2$) ile belirsiz eşleşmeler elenir. Ardından **RANSAC (Random Sample Consensus)** algoritması aykırı eşleşmeleri (outliers) dışlayarak iki düzlem arasındaki $3 \times 3$ projektif dönüşüm matrisini (**Homografi** $H$) kestirir.
3. **Projektif Bükme ve Yumuşak Harmanlama (Feather Blending):**
   Sağ görüntü $H$ matrisi ile sol görüntünün koordinat uzayına dönüştürülür. Örtüşme bölgesinde sert dikiş çizgilerini önlemek için her iki görüntünün geçerli maske sınırlarına olan Öklid uzaklığı (`cv2.distanceTransform`) üzerinden ağırlıklı ortalama alınır.

---

## 🔄 İşlem Boru Hattı

```mermaid
flowchart LR
    A["Sol & Sağ Görüntüler"] --> B["ORB / SIFT Anahtar Nokta Çıkarımı"]
    B --> C["BFMatcher + Lowe Oran Testi (0.75)"]
    C --> D["RANSAC Homografi (3x3 H)"]
    D --> E["Perspektif Bükme + Feather Blending"]
    E --> F["Sol | Sağ | Panorama Montajı"]
```

---

## 💻 Kullanım ve CLI Örnekleri

Tüm örnekler **headless (ekransız)** ortamda güvenle çalışır ve Türkçe karakter içeren Unicode dosya yollarını destekler.

```powershell
# Örnek veya sentetik şehir manzarası çifti ile ORB demo çalıştır
python projects/panorama_stitcher/stitcher.py --demo --output out_panorama.png

# SIFT tanımlayıcısı ile kendi görüntü çiftinizi birleştirin
python projects/panorama_stitcher/stitcher.py --left sol.png --right sag.png --detector sift --output out_sift.png
```

### Python API

```python
from projects.panorama_stitcher.stitcher import stitch_panorama

res = stitch_panorama(left_img, right_img, detector="orb")
# res anahtarları: "panorama", "homography", "num_matches", "inliers", "montage"
```
