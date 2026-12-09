# 📐 Stereo Depth Estimator (`stereo_depth_estimator`)

Doğrultulmuş (rectified) sol ve sağ stereo kamera görüntülerinden **Semi-Global Block Matching (StereoSGBM)** algoritması ile yoğun disparite (kayma) haritası çıkaran, üçgenleme formülüyle metrik derinlik ($Z$) hesaplayan ve **INFERNO** ısı haritası üreten 3B derinlik kestirim aracıdır.

---

## 🧠 Teorik Arka Plan

1. **Epipolar Geometri ve Disparite ($d$):**
   Paralel eksenli iki kamerada aynı 3B noktanın sol görüntüdeki yatay konumu ($x_L$) ile sağ görüntüdeki yatay konumu ($x_R$) arasındaki fark **disparite** olarak adlandırılır:
   $$d = x_L - x_R$$
   Kameraya yakın nesneler daha büyük disparite değerine, uzak arka planlar ise daha küçük disparite değerine sahiptir.
2. **StereoSGBM (Semi-Global Block Matching):**
   Yerel blok eşleştirmenin gürültüye duyarlılığını azaltmak için birden fazla yönde (8 yönlü dinamik programlama) komşu pikseller arasındaki disparite süreksizliklerini ($P_1, P_2$ cezaları) en aza indirerek pürüzsüz ve keskin derinlik sınırları üretir.
3. **Metrik Derinlik Hesabı:**
   Odak uzaklığı piksel cinsinden $f$, iki kamera merkezi arasındaki taban mesafesi metre cinsinden $B$ olmak üzere her pikselin metrik derinliği:
   $$Z = \frac{f \cdot B}{d}$$
   formülü ile metre ($m$) biriminde elde edilir.

---

## 🔄 İşlem Boru Hattı

```mermaid
flowchart LR
    A["Sol & Sağ Stereo Çifti"] --> B["Gri Tonlamalı Doğrulama"]
    B --> C["StereoSGBM Disparite Haritası (d)"]
    C --> D["Metrik Derinlik (Z = f * B / d)"]
    D --> E["INFERNO Isı Haritası"]
    E --> F["2x2 Karşılaştırma Montajı"]
```

---

## 💻 Kullanım ve CLI Örnekleri

Tüm örnekler **headless (ekransız)** ortamda güvenle çalışır ve Türkçe karakter içeren Unicode dosya yollarını destekler.

```powershell
# Çok katmanlı dokulu sentetik stereo çift ile demo çalıştır
python projects/stereo_depth_estimator/depth_estimator.py --demo --output out_stereo.png

# Kendi stereo görüntü çiftiniz ve kamera parametrelerinizle çalıştırın
python projects/stereo_depth_estimator/depth_estimator.py --left sol.png --right sag.png --focal 620 --baseline 0.15 --output out_depth.png
```

### Python API

```python
from projects.stereo_depth_estimator.depth_estimator import estimate_stereo_depth

res = estimate_stereo_depth(left_img, right_img, focal_px=500.0, baseline_m=0.12)
# res anahtarları: "disparity", "depth_m", "depth_colormap", "montage"
```
