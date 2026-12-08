# 🎨 Virtual Painter (`virtual_painter`)

HSV renk uzayında mavi bir işaretçi (stylus) ucunu gerçek zamanlı veya kare dizileri üzerinde takip ederek sanal bir tuval (`canvas`) üzerine kesintisiz çizgiler çizen ve çizimi sahne ile harmanlayan artırılmış gerçeklik çizim uygulamasıdır.

---

## 🧠 Teorik Arka Plan

1. **HSV Renk Segmentasyonu:**
   Aydınlatma değişimlerine RGB'ye kıyasla çok daha dayanıklı olan **HSV (Hue, Saturation, Value)** uzayında hedef renk aralığı (`lower_hsv`, `upper_hsv`) `cv2.inRange` ile maskelenir.
2. **Morfolojik Gürültü Giderme ve Moment Merkezleme:**
   Maske üzerindeki küçük parazitler `MORPH_OPEN` ve `MORPH_CLOSE` ile temizlenir. En büyük konturun 0. ve 1. derece görüntü momentleri ($m_{00}, m_{10}, m_{01}$) kullanılarak işaretçi merkezi $(c_x, c_y)$ piksel altı hassasiyetle bulunur:
   $$c_x = \frac{m_{10}}{m_{00}}, \quad c_y = \frac{m_{01}}{m_{00}}$$
3. **Durum Tabanlı Çizgi Sürekliliği (`prev_point`):**
   Önceki karenin ucu $(p_x, p_y)$ ile mevcut uç $(c_x, c_y)$ arasına `cv2.LINE_AA` ile çizgi çekilir. Kalem kameradan çıktığında (`tip is None`) `prev_point` sıfırlanarak kopuk çizgilerin istenmeden birleşmesi önlenir.
4. **Tuval Harmanlama (Alpha Compositing):**
   Yalnızca çizim yapılmış pikseller üzerinde canlı kare ile sanal tuval karıştırılır.

---

## 🔄 İşlem Boru Hattı

```mermaid
flowchart LR
    A["Giriş BGR Kare"] --> B["BGR -> HSV Dönüşümü"]
    B --> C["inRange Maskeleme + Morfoloji"]
    C --> D["En Büyük Kontur & Moment Merkezi"]
    D --> E["prev_point -> cur_point Çizim"]
    E --> F["Tuval + Kare Harmanlama"]
```

---

## 💻 Kullanım ve CLI Örnekleri

```powershell
# Sentetik Lissajous mavi stylus yörüngesi ile headless demo
python projects/virtual_painter/painter.py --demo --output out_painter.png

# Kamera (webcam) ile yakalama ve tuval çıktısı alma
python projects/virtual_painter/painter.py --camera 0 --output out_cam_painter.png
```

### Python API

```python
from projects.virtual_painter.painter import VirtualPainter

painter = VirtualPainter(canvas_shape=(480, 640))
annotated = painter.process_frame(frame)
painter.reset_canvas()
```
