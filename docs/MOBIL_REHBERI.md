# Mobil uygulamayı çalıştırma rehberi

Yapı: telefon (Expo Go) fotoğrafı çeker → aynı Wi-Fi'daki dizüstünde çalışan FastAPI sunucusuna gönderir →
sunucu YOLO modeliyle elemanları bulur → kutulu görsel ve sınıf sayıları telefona döner.

| Parça | Dosya |
|---|---|
| Tespit fonksiyonları | `src/detection.py` |
| Sunucu | `server/api.py` (`/saglik`, `/tespit`) |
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
6. **Fotoğraf çek** veya **Galeriden seç** → birkaç saniye sonra kutulu sonuç ve eleman sayıları gelir.

## Sorun giderme
- "Bağlanılamadı / zaman aşımı": IP yanlış, iki cihaz farklı ağda veya güvenlik duvarı 8000 portunu kapatıyor.
- "Model henüz yok": `models/best.pt` yerinde değil.
- İlk tespit 10-20 sn sürebilir (model CPU belleğine yükleniyor); sonrakiler daha hızlıdır.
