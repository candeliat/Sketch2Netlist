# Mobil uygulamayı çalıştırma rehberi

Yapı: telefon (Expo Go) fotoğrafı çeker → aynı Wi-Fi'daki dizüstünde çalışan FastAPI sunucusuna gönderir →
sunucu YOLO modeliyle elemanları bulur → kutulu görsel ve sınıf sayıları telefona döner.

| Parça | Dosya |
|---|---|
| Tespit fonksiyonları | `src/detection.py` |
| Değer okuma (OCR) | `src/ocr.py` |
| Sunucu | `server/api.py` (`/saglik`, `/tespit`, `/degerler`) |
| Telefon uygulaması | `mobile/App.tsx`, `mobile/src/api.ts`, `mobile/src/settings.ts` (Expo SDK 58) |

## Bir kerelik hazırlık
1. Telefona **Expo Go** uygulamasını kurun (Play Store / App Store). SDK 58'i destekleyen güncel sürüm olmalı.
2. Kaggle eğitimi bitince `best.pt` dosyası `models/best.pt` olarak konur (Claude indirir).

## Her çalıştırmada
1. Dizüstü ve telefon **aynı Wi-Fi**'da olsun.
2. Sunucuyu başlatın (proje kökünde, PowerShell):
   ```powershell
   . .\ortam.ps1
   python -m uvicorn server.api:app --host 0.0.0.0 --port 8000
   ```
   Açılışta modeller yüklenir (1-2 dk); "Modeller hazır" yazınca kullanmaya başlayın.
   İlk seferde Windows Güvenlik Duvarı sorarsa **Özel ağlar** için izin verin (yoksa telefon bağlanamaz).
3. Dizüstünün IP adresini bulun: `ipconfig` → Wi-Fi bağdaştırıcısındaki "IPv4 Adresi" (ör. 192.168.1.23).
4. Yeni bir PowerShell penceresinde uygulamayı başlatın:
   ```powershell
   cd mobile
   $env:npm_config_cache="D:\Devsem_goruntu_i\.cache\npm"
   npx expo start
   ```
   Çıkan QR kodu telefonda Expo Go ile (iPhone'da kamera ile) okutun.
5. Uygulamada sunucu adresine `http://<IP>:8000` yazıp **Test**'e basın. "Bağlandı, model hazır" görmelisiniz.
6. **Fotoğraf çek** veya **Galeriden seç** → birkaç saniye sonra kutulu sonuç ve eleman sayıları gelir (**Elemanlar** sekmesi).
7. **Değerler** sekmesinde **Değerleri oku**'ya basın: yazılar okunur ve elemanlara bağlanır. Her satırda düzeltilmiş değer ve
   parantez içinde OCR'ın ham okuması görünür. İşlemcide yazı başına ~0,5 sn sürer; ilk istekte OCR modeli de yüklenir.

## Web'de çalıştırma (telefonsuz deneme)
Aynı uygulama tarayıcıda da açılır; sunucu aynı bilgisayardaysa adres `http://localhost:8000` olarak hazır gelir.
```powershell
cd mobile
$env:npm_config_cache="D:\Devsem_goruntu_i\.cache\npm"
npx expo start --web --port 8082
```
- **Fotoğraf yükle:** dosyayı alana sürükleyip bırakın ya da tıklayıp seçin.
- **Fotoğraf çek:** bilgisayar kamerası açılır, **Çek** ile kare alınır (tarayıcı kamera izni sorar).
- `CI=1` ile başlatmayın: Metro dosya değişikliklerini izlemez, eski sürüm sunulur.

## Sorun giderme
- "Bağlanılamadı / zaman aşımı": IP yanlış, iki cihaz farklı ağda veya güvenlik duvarı 8000 portunu kapatıyor.
- "Model henüz yok": `models/best.pt` yerinde değil.
- İlk tespit 10-20 sn sürebilir (model CPU belleğine yükleniyor); sonrakiler daha hızlıdır.
