# 🎧 Sahne DJ - Complete Studio (v1.5.5)

**Sahne DJ**, Linux tabanlı sistemler (Debian, Ubuntu, Pardus, Linux Mint vb.) için Python ile geliştirilmiş, gerçek zamanlı ses işleme ve miksaj yeteneklerine sahip tam donanımlı bir DJ stüdyosu yazılımıdır.

---

## ✨ Temel Özellikler

* **Çift Deck Mimarisi (Deck A & Deck B):** Bağımsız oynatma, hız kontrolü (Tempo/Pitch), BPM algılama ve tek tuşla **SYNC** (tempo eşitleme).
* **WSOLA Key-Lock Motoru:** Parça hızını değiştirirken sesin tonunu (perdesini) bozmayan sabit güçlü algoritmik zaman esnetme.
* **Canlı Görselleştirme:** 
  * Üst kısımda yakınlaştırılabilir (Zoom +/-) çift kanallı kayan dalga formları (Scrolling Waveforms) ve vuruş ızgaraları (Beatgrid).
  * Her deck yanında dönen plak animasyonu ve 12 bantlı canlı mini spektrum analizörü (ekolayzer).
  * Mikser üzerinde kanal bazlı LED VU metreler.
* **Profesyonel Mikser & Efektler:**
  * Her kanal için 3-bant ekolayzer (**HIGH, MID, LOW**) ve bağımsız ses kontrolü.
  * Yumuşak geçişli **Crossfader** ve anlık **ECHO** / **FILTER** efektleri.
* **Hot Cue & Loop:** Her deck için 4 adet atanabilir Hot Cue noktası ve 4 vuruşluk otomatik döngü (Loop).
* **Akıllı Auto-DJ:** Çalma listesindeki parçalar arasında ayarlanabilir geçiş süresiyle (2–20 saniye) otomatik crossfade miksajı.
* **Canlı Miks Kaydı (REC):** Yapılan performansı doğrudan **48000 Hz Stereo WAV** formatında masaüstüne kaydetme.
* **Kütüphane & Tema Desteği:** Sürükle-bırak destekli müzik kütüphanesi, kalıcı çalma listesi ve 3 farklı arayüz teması (*Cyber Neon, Classic Winamp, Light Studio*).

---

## 📦 Kurulum (.deb Paketi ile)

```bash
sudo dpkg -i sahne-dj_1.5.5_all.deb
sudo apt-get install -f
```

Başlatmak için:
```bash
sahne-dj
```

---

## ⌨️ Klavye Kısayolları

| Tuş | İşlev |
| :--- | :--- |
| **`A`** | Deck A Oynat / Duraklat |
| **`L`** | Deck B Oynat / Duraklat |
| **`Sol / Sağ Ok`** | Crossfader'ı sola veya sağa kaydır |
| **`Space` (Boşluk)** | Tüm deckleri durdur / başlat |
| **`Sağ Tık` (Tempo Sürgüsü)** | Tempoyu %100 (1.0x) normal hızına sıfırla |
| **`Sağ Tık` (C1–C4)** | İlgili Hot Cue noktasını sil |
| **`Çift Tık` (Potanslar)** | EQ veya efekt düğmesini varsayılan konumuna sıfırla |

---

## 👤 Geliştirici & İletişim

* **Geliştirici & Proje Sahibi:** Oğuz Ertürk
* **Konum:** Bursa, Türkiye
* **Telefon:** +90 539 975 13 86
* **Sürüm:** 1.5.5

---

## 📄 Lisans

© 2026 **Oğuz Ertürk**. Tüm hakları saklıdır.


## ☕ Projeye Destek Ol

Sahne DJ projesinin geliştirilmesine katkıda bulunmak isterseniz:

- **Banka:** Ziraat Bankası
- **Alıcı:** Oğuz Ertürk
- **IBAN:** `TR0001004007107314115006`
