# 05 — Yapay Zekâ Entegrasyonu: Klasik Dedektörlerden OpenCV DNN ve YOLO'ya

> **Modül 01–04 Köprüsü:** İlk dört modülde ham piksellerden renk uzaylarına (`01`), konvolüsyon/frekans filtrelerine (`02`), el yapımı gradyan/anahtar nokta özniteliklerine (`03`) ve morfolojik bölütlemeye (`04`) uzanan klasik bilgisayarla görü boru hattını inşa ettik. Bu son modül, el yapımı özniteliklerden (Haar dalgacıkları ve HOG gradyan histogramları) öğrenilmiş evrişimli sinir ağlarına (**OpenCV DNN / ONNX / YOLO**) geçişi, tensör ön işleme (`letterbox_image`) ve örtüşen kutu bastırma (`apply_nms`) mühendisliğiyle birleştirir.

Bu doküman, **VisionMaster** müfredatının beşinci (son) modülüdür. Tüm teorik kavramların çalışan Python/OpenCV karşılıkları [`src/ai_vision.py`](../src/ai_vision.py) modülünde yer almaktadır.

---

## İçindekiler

1. [Klasik Nesne Tespiti: Haar Cascade ve HOG + Doğrusal SVM](#1-klasik-nesne-tespiti-haar-cascade-ve-hog--doğrusal-svm)
2. [Non-Maximum Suppression (NMS) ve IoU Geometrisi](#2-non-maximum-suppression-nms-ve-iou-geometrisi)
3. [Derin Öğrenme Ön İşleme: Letterbox ve 4B NCHW Blob](#3-derin-öğrenme-ön-işleme-letterbox-ve-4b-nchw-blob)
4. [OpenCV DNN Çıkarımı ve YOLOv5/YOLOv8 Tensör Çözümleme](#4-opencv-dnn-çıkarımı-ve-yolov5yolov8-tensör-çözümleme)
5. [Mühendislik Tuzakları & En İyi Uygulamalar](#5-mühendislik-tuzakları--en-i̇yi-uygulamalar)
6. [Uygulamalı Notebooklar ve Modül Referansı](#6-uygulamalı-notebooklar-ve-modül-referansı)

---

## 1. Klasik Nesne Tespiti: Haar Cascade ve HOG + Doğrusal SVM

### 1.1 Viola-Jones Haar Cascade (`detect_faces_haar`, `detect_eyes_haar`)
Paul Viola ve Michael Jones (2001), dikdörtgen parlaklık farkı özniteliklerini her ölçekte sabit $\mathcal{O}(1)$ sürede hesaplamak için **İntegral Görüntü (Integral Image / Summed Area Table)** kullanmıştır:

$$II(y, x) = \sum_{y' \le y} \sum_{x' \le x} I(y', x')$$

Herhangi bir $(x_1, y_1, x_2, y_2)$ dikdörtgeninin toplam yoğunluğu yalnızca dört köşe okumasıyla bulunur: $S = II(y_2, x_2) - II(y_1, x_2) - II(y_2, x_1) + II(y_1, x_1)$. AdaBoost ile seçilen zayıf sınıflandırıcılar bir **kademeli (cascade) ağaç** yapısında dizilerek arka plan pencerelerini ilk aşamalarda hızla eler.
- `detect_faces_haar()` OpenCV'nin yerleşik `haarcascade_frontalface_default.xml` modelini, `detect_eyes_haar()` ise `haarcascade_eye.xml` modelini yükler.
- Her iki fonksiyon da aydınlatma farklarını azaltmak için görüntüyü dahili olarak gri tonlamaya çevirip `cv2.equalizeHist()` ile eşitler ve `(x, y, w, h)` tam sayı dörtlüleri listesi döndürür.

### 1.2 HOG + Doğrusal SVM (`detect_people_hog`)
Dalal & Triggs (2005) yaya tespiti için görüntüyü $8 \times 8$ piksellik hücrelere böler, her pikselin gradyan genliği $m$ ve yönelimi $\theta$'yı $9$ açılı histograma oylar. Aydınlatma değişimlerine dayanıklılık için $2 \times 2$ hücrelik bloklar $L_2$-normuyla normalize edilir:

$$\mathbf{v}_{\text{norm}} = \frac{\mathbf{v}}{\sqrt{\|\mathbf{v}\|_2^2 + \varepsilon^2}}$$

Standart $64 \times 128$ pencere $7 \times 15 = 105$ bloktan oluşur; $105 \times 36 = 3780$ boyutlu öznitelik vektörü önceden eğitilmiş bir **Doğrusal SVM** ile puanlanır.

```mermaid
flowchart LR
    IN["Giriş Görüntüsü\n(H, W, 3) BGR"] --> CL["Klasik Yol\ndetect_faces_haar() / detect_people_hog()"]
    IN --> LB["DNN Ön İşleme\nletterbox_image() -> blobFromImage()"]
    LB --> NET["DNNDetector.net\nONNX / Caffe / Darknet Forward"]
    NET --> DEC["postprocess_yolo()\nYOLOv8 / YOLOv5 Çözümleme"]
    DEC --> NMS["apply_nms()\nIoU Tabanlı Kutu Eleme"]
    CL --> OUT["Nihai Tespitler\n(x, y, w, h) + Güven Skoru"]
    NMS --> OUT
```

---

## 2. Non-Maximum Suppression (NMS) ve IoU Geometrisi

Kayan pencere ve tek-aşamalı YOLO dedektörleri aynı nesne etrafında çok sayıda örtüşen aday kutu üretir. İki $B_i$ ve $B_j$ kutusunun çakışma oranı **Intersection over Union (IoU)** metriğiyle ölçülür:

$$\operatorname{IoU}(B_i, B_j) = \frac{\operatorname{Alan}(B_i \cap B_j)}{\operatorname{Alan}(B_i \cup B_j)} = \frac{\operatorname{Alan}(B_i \cap B_j)}{\operatorname{Alan}(B_i) + \operatorname{Alan}(B_j) - \operatorname{Alan}(B_i \cap B_j)}$$

`apply_nms()` önce güven skoru `score_threshold` altında kalan kutuları eler, kalanları skora göre azalan sırada dizer, en yüksek skorlu $B^*$ kutusunu seçer ve $\operatorname{IoU}(B^*, B_k) > \tau_{\text{NMS}}$ koşulunu sağlayan tüm yedek kutuları bastırır (`cv2.dnn.NMSBoxes`).

---

## 3. Derin Öğrenme Ön İşleme: Letterbox ve 4B NCHW Blob

Sinir ağları sabit boyutlu girdi tensörleri (örn. $640 \times 640$) bekler. Görüntüyü doğrudan germek (squash resize) nesne geometrisini bozar ve doğruluk kaybına yol açar.

### 3.1 Oran Korumalı Dolgulama (`letterbox_image`)
Görüntüyü taşmadan sığdıran en büyük ölçek oranı $r$ hesaplanır ve kalan boşluk sabit gri renkle `(114, 114, 114)` simetrik olarak doldurulur:

$$r = \min\left(\frac{H_{\text{target}}}{H_{\text{orig}}}, \, \frac{W_{\text{target}}}{W_{\text{orig}}}\right), \qquad \text{pad}_w = \left\lfloor \frac{W_{\text{target}} - W_{\text{new}}}{2} \right\rceil, \quad \text{pad}_h = \left\lfloor \frac{H_{\text{target}} - H_{\text{new}}}{2} \right\rceil$$

### 3.2 Tensör Normalizasyonu (`DNNDetector.preprocess`)
`cv2.dnn.blobFromImage()` görüntüyü $(N, C, H, W)$ düzenine (`NCHW`) çevirir, `swapRB=True` ile **BGR $\to$ RGB** kanal sırasını düzeltir ve `scale=1/255.0` ile piksel yoğunluklarını $[0.0, 1.0]$ `float32` aralığına ölçekler.

---

## 4. OpenCV DNN Çıkarımı ve YOLOv5/YOLOv8 Tensör Çözümleme

`DNNDetector(model_path=None, config_path=None)` sınıfı hem tam uçtan uca ONNX/Caffe/Darknet çıkarımını (`predict()`) hem de ağırlık dosyası olmadan çevrimdışı ön/son işlemeyi (`preprocess()`, `postprocess_yolo()`) destekler:

- **YOLOv5 Çıktı Düzeni `(1, N, 5+C)`:** Her satır `[cx, cy, w, h, obj_conf, cls_0, ..., cls_{C-1}]` biçimindedir; toplam güven skoru $\text{conf} = p_{\text{obj}} \cdot \max_c p_c$ olarak hesaplanır.
- **YOLOv8 Çıktı Düzeni `(1, 4+C, N)`:** Nesnelik (objectness) kolonu kaldırılmıştır (anchor-free); matris transpoze edildikten (`arr.T`) sonra doğrudan $\text{conf} = \max_c p_c$ kullanılır.
- **Koordinat Geri Eşleme:** Ağ çıktısındaki $(c_x, c_y, w, h)$ kutu koordinatları letterbox dolgusu ve ölçeği geri alınarak orijinal görüntü uzayına taşınır ve ardından `apply_nms()` ile süzülür:
  $$x_1 = \frac{(c_x - w/2) - \text{pad}_w}{r}, \qquad y_1 = \frac{(c_y - h/2) - \text{pad}_h}{r}$$
  $$x_2 = \frac{(c_x + w/2) - \text{pad}_w}{r}, \qquad y_2 = \frac{(c_y + h/2) - \text{pad}_h}{r}$$

Sonuç olarak `postprocess_yolo()` ve `predict()` yöntemleri, her tespit için `{"box": (x, y, w, h), "class_id": int, "confidence": float}` sözlüklerinden oluşan temiz bir liste döndürür.

| Yaklaşım | Öznitelik Kaynağı | Donanım İhtiyacı | Hız & Esneklik | Güçlü / Zayıf Yön |
| :--- | :--- | :--- | :--- | :--- |
| **Haar Cascade** | El yapımı dikdörtgen farkları | Yalnızca CPU | Çok hızlı; sadece sabit poz | Ön yüzlerde hızlı, yan açı ve ışıkta kırılgan |
| **HOG + Linear SVM** | Yönlü gradyan histogramı | Yalnızca CPU | Orta hız; min $64 \times 128$ pencere | Ayakta duran yayalarda tutarlı, kalabalıkta sınırlı |
| **OpenCV DNN / YOLO** | Çok katmanlı öğrenilmiş CNN | CPU veya CUDA/OpenVINO | Gerçek zamanlı, çok sınıflı | Yüksek doğruluk ve genelleme; ONNX ağırlığı gerekir |

```python
import numpy as np
from src.preprocessing import load_image
from src.ai_vision import (
    DNNDetector,
    apply_nms,
    detect_eyes_haar,
    detect_faces_haar,
    detect_people_hog,
    letterbox_image,
)

img = load_image("data/samples/shapes_scene.png")
faces = detect_faces_haar(img, scale_factor=1.1, min_neighbors=5, min_size=(30, 30))
eyes = detect_eyes_haar(img, scale_factor=1.1, min_neighbors=5)
people_boxes, people_scores = detect_people_hog(img, win_stride=(8, 8), scale=1.05)

# Doğrudan kutu/skor listeleri üzerinde bağımsız NMS
kept_indices = apply_nms(people_boxes, people_scores, score_threshold=0.5, nms_threshold=0.4)

# Oran korumalı letterbox + ağırlıksız çevrimdışı ön/son işleme hattı
padded, ratio, (pad_w, pad_h) = letterbox_image(img, target_size=(640, 640))
detector = DNNDetector(model_path=None)
blob, ratio, pad = detector.preprocess(img, input_size=(640, 640), swap_rb=True)

# Örnek sentetik YOLOv8 çıktısı (1, 4+C, N) çözümü
dummy_yolo_out = np.zeros((1, 84, 100), dtype=np.float32)
detections = detector.postprocess_yolo(
    dummy_yolo_out,
    orig_shape=img.shape[:2],
    ratio=ratio,
    pad=pad,
    conf_thresh=0.25,
    nms_thresh=0.45,
)

# Gerçek ONNX modeli yüklendiğinde tek satırda uçtan uca çıkarım:
# yolo = DNNDetector("models/yolov8n.onnx")
# results = yolo.predict(img, input_size=(640, 640), conf_thresh=0.25, nms_thresh=0.45)
```

> **Not:** `DNNDetector` sınıfına geçersiz bir model yolu verildiğinde `FileNotFoundError`, `model_path=None` iken `predict()` çağrıldığında ise `RuntimeError` yükseltilir. Bu sayede çevrimdışı birim testlerinde `preprocess` ve `postprocess_yolo` güvenle doğrulanabilir.

---

## 5. Mühendislik Tuzakları & En İyi Uygulamalar

1. **BGR vs RGB (`swapRB=True`) Unutkanlığı:** PyTorch/ONNX tabanlı neredeyse tüm modern modeller **RGB** ile eğitilir. `blobFromImage(..., swapRB=False)` bırakılırsa model mavi ve kırmızı kanalları ters görür ve güven skorları dramatik biçimde düşer.
2. **YOLOv8 vs YOLOv5 Tensör Şekli Karışıklığı:** YOLOv8 çıktısı `(1, 4+C, N)` şeklindedir ve objectness skoru içermez; YOLOv5 ise `(1, N, 5+C)` şeklindedir. Yanlış eksen varsayımı sınırsız veya sıfır tespit üretir (`postprocess_yolo` şekli otomatik ayırt eder).
3. **Letterbox Geri Dönüşümünde Dolgu Çıkarmama:** Tahmin kutularını `orig_shape` boyutuna ölçeklerken `pad_w` ve `pad_h` ofsetlerini çıkarmamak kutuların görüntü kenarlarına kaymasına yol açar.
4. **Windows Unicode ONNX Model Yolu:** OpenCV `cv2.dnn.readNetFromONNX()` Türkçe karakterli yollarda `cv2.error` verebilir. `DNNDetector.__init__` bu durumda dosyayı Python `open(..., "rb")` tamponundan okuyarak güvenli yükleme yapar.
5. **Haar Eşitleme ve HOG Minimum Boyut:** Haar dedektörü parlaklık değişimlerine duyarlı olduğundan öncesinde `cv2.equalizeHist` gerektirir; `detect_people_hog()` ise en az $64 \times 128$ boyutunda giriş bekler (daha küçük resimlerde güvenli olarak `([], [])` döner).

---

## 6. Uygulamalı Notebooklar ve Modül Referansı

Bu dokümandaki tüm teoriyi adım adım deneyimlemek için aşağıdaki interaktif notebookları sırayla çalıştırın:

1. [`01_haar_and_hog.ipynb`](../notebooks/05_ai_integration/01_haar_and_hog.ipynb) — İntegral görüntü mantığı, Haar yüz/göz kademeli tespiti ve HOG + Doğrusal SVM ile yaya tespiti.
2. [`02_opencv_dnn_and_yolo.ipynb`](../notebooks/05_ai_integration/02_opencv_dnn_and_yolo.ipynb) — Letterbox ön işleme, `NCHW` blob üretimi, YOLOv5/YOLOv8 tensör çözümleme ve IoU tabanlı NMS uygulaması.

Çekirdek API: [`src/ai_vision.py`](../src/ai_vision.py)
