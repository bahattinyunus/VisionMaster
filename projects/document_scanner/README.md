# 📄 Perspective Document Scanner (`document_scanner`)

Eğik veya perspektif açıyla çekilmiş belge fotoğraflarını otomatik olarak algılayan, 4 köşesini sıralayarak **kuşbakışı (top-down)** dikdörtgene dönüştüren ve okunabilirliği artırmak için uyarlanabilir eşikleme (adaptive thresholding) uygulayan belge tarama modülüdür.

---

## 🧠 Teorik Arka Plan

1. **Kenar ve Kontur Tespiti (Canny + Morfolojik Kapanma):**
   Görüntü gri tona çevrilip Gaussian bulanıklaştırma ile doku gürültüsü azaltılır. Canny kenar çıkarımı sonrası uygulanan morfolojik kapatma (`MORPH_CLOSE`), belge sınırlarındaki küçük kopuklukları birleştirir.
2. **Çokgen Yaklaşımı (`approxPolyDP`):**
   Alanı en büyük konveks 4 köşeli kontur (`len(approx) == 4`) belge sınırları olarak seçilir.
3. **Köşe Sıralama (`order_points`):**
   4 nokta şu saat yönü düzenine oturtulur:
   - **Sol-Üst (TL):** $x + y$ toplamı en küçük nokta
   - **Sağ-Alt (BR):** $x + y$ toplamı en büyük nokta
   - **Sağ-Üst (TR):** $y - x$ farkı en küçük nokta
   - **Sol-Alt (BL):** $y - x$ farkı en büyük nokta
4. **Perspektif Homografi (`four_point_transform`):**
   Hedef dikdörtgen boyutları Öklid kenar uzunluklarından hesaplanır; `getPerspectiveTransform` ve `warpPerspective` ile sayfa düzleştirilir.
5. **Kontrast ve Eşikleme:**
   CLAHE + Gaussian Adaptive Thresholding ile gölge farkları giderilip net siyah-beyaz tarama çıktısı elde edilir. 4 köşeli kontur bulunamazsa tam çerçeve üzerinde güvenli geri dönüş (fallback) uygulanır.

---

## 🔄 İşlem Boru Hattı

```mermaid
flowchart LR
    A["Giriş Görüntüsü"] --> B["Gri Ton + Blur + Canny"]
    B --> C["Morfolojik Kapanma & Kontur Arama"]
    C --> D{"4 Köşeli Konveks Kontur?"}
    D -- "Evet" --> E["order_points + four_point_transform"]
    D -- "Hayır (Fallback)" --> F["Tam Görüntü"]
    E --> G["CLAHE + Adaptive Threshold"]
    F --> G
    G --> H["Taranmış Belge Çıktısı"]
```

---

## 💻 Kullanım ve CLI Örnekleri

```powershell
# Sentetik eğik belge ile headless demo (yan yana karşılaştırma kaydeder)
python projects/document_scanner/scanner.py --demo --output out_scanner_demo.png

# Gerçek bir belge fotoğrafını tarayıp kaydet
python projects/document_scanner/scanner.py --input path/to/belge.jpg --output taranmis_belge.png
```

### Python API

```python
from projects.document_scanner.scanner import order_points, four_point_transform, scan_document

scanned, quad = scan_document(image)
```
