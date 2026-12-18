# Kaggle'da Çalıştırma Rehberi

Karar (04.12.2026): Tüm eğitim Kaggle'da. Colab kullanılmıyor. Not defterlerini Claude, Kaggle API ile yükleyip çalıştırıyor;
kullanıcı her komutu onaylıyor.

## Not defterleri
| Not defteri | Kaggle adresi (slug) | Donanım | Girdi |
|---|---|---|---|
| `notebooks/kaggle_1_veri_hazirlama.ipynb` | `kaggle-1-veri-hazirlama` | CPU, Internet açık | — (Zenodo'dan indirir) |
| `notebooks/kaggle_2_egitim.ipynb` (temel, 1024) | `kaggle-2-egitim` | GPU T4, Internet açık | kaggle-1 çıktısı |
| `notebooks/kaggle_3_egitim_1280.ipynb` (deney, 1280) | `kaggle-3-egitim-1280` | GPU T4, Internet açık | kaggle-1 çıktısı |
| `notebooks/kaggle_4_esikleme.ipynb` (Aşama 3, eşikleme karşılaştırması) | `kaggle-4-esikleme` | CPU, Internet açık | kaggle-1 çıktısı |
| `notebooks/kaggle_5_ocr.ipynb` (Aşama 5, OCR okumaları) | `kaggle-5-ocr` | GPU T4, Internet açık | kaggle-1 ve kaggle-3 çıktıları |
| `notebooks/kaggle_6_ocr_egitim.ipynb` (Aşama 5b, OCR ince ayarı) | `kaggle-6-ocr-egitim` | GPU T4, Internet açık | kaggle-1 çıktısı |
| `notebooks/kaggle_7_ocr_aday.ipynb` (Aşama 5c, ince ayarlı OCR ölçümü) | `kaggle-7-ocr-aday` | GPU T4, Internet açık | kaggle-1, kaggle-3, kaggle-6 çıktıları |
| `notebooks/kaggle_8_tel.ipynb` (Aşama 6, tel bağlantıları) | `kaggle-8-tel` | CPU, Internet açık | kaggle-1 ve kaggle-3 çıktıları |
| `notebooks/kaggle_9_yon.ipynb` (Aşama 7, eleman yön modeli) | `kaggle-9-yon` | GPU T4, Internet açık | kaggle-1 çıktısı |
| `notebooks/kaggle_10_netlist.ipynb` (Aşama 7, uçtan uca netlist + ngspice) | `kaggle-10-netlist` | CPU, Internet açık | kaggle-1, kaggle-3, kaggle-7, kaggle-9 ve (varsa) kaggle-15 çıktıları |
| `notebooks/kaggle_11_hcd_inceleme.ipynb` (Digitize-HCD incelemesi) | `kaggle-11-hcd-inceleme` | CPU, Internet açık | Digitize-HCD veri seti |
| `notebooks/kaggle_12_ek_veri.ipynb` (CGHD + HCD eğitimi) | `kaggle-12-ek-veri` | GPU T4, Internet açık | kaggle-1, kaggle-3, Digitize-HCD |
| `notebooks/kaggle_13_sentetik.ipynb` (CGHD + HCD + sentetik eğitim) | `kaggle-13-sentetik` | GPU T4, Internet açık | kaggle-1, kaggle-3, Digitize-HCD |
| `notebooks/kaggle_14_model_karsilastirma.ipynb` (k3 / k12 / k13 bağlantı F1'i) | `kaggle-14-model-karsilastirma` | CPU, Internet açık | kaggle-1, 3, 7, 9, 12, 13 çıktıları |
| `notebooks/kaggle_15_akim.ipynb` (akım kaynağı sınıflarıyla eğitim → `models/akim.pt`) | `kaggle-15-akim` | GPU T4, Internet açık | kaggle-1, kaggle-3, Digitize-HCD |
| `notebooks/kaggle_16_akim_karsilastirma.ipynb` (k3 / k15 bağlantı F1'i) | `kaggle-16-akim-karsilastirma` | CPU, Internet açık | kaggle-1, 3, 7, 9, 15 çıktıları |

`kaggle/<klasör>/kernel-metadata.json` dosyaları bu ayarları tutar; `code_file` doğrudan `notebooks/` altındaki dosyayı gösterir.

## Bir kerelik hazırlık (kullanıcı yapar)
1. kaggle.com → Settings → Account → **Phone Verification** (bu olmadan Internet ve GPU açılmaz).
2. kaggle.com → Settings → **API → Generate New Token** → anahtarı kopyalayın.
3. Anahtarı şu dosyaya kaydedin (tek satır, başka bir şey olmadan): `%USERPROFILE%\.kaggle\access_token`
   PowerShell ile:
   ```powershell
   New-Item -ItemType Directory -Force "$env:USERPROFILE\.kaggle" | Out-Null
   Set-Content -NoNewline -Encoding ascii "$env:USERPROFILE\.kaggle\access_token" "BURAYA_ANAHTAR"
   ```

## Akış (Claude çalıştırır)
1. **kaggle-1, Tur 1** (`MAPPING_APPROVED = False`): `kaggle kernels push -p kaggle/k1_veri` →
   `kaggle kernels status` ile izlenir → `kaggle kernels output ... --file-pattern "rapor/.*"` ile rapor indirilir → eşleme birlikte onaylanır.
2. **kaggle-1, Tur 2** (`MAPPING_APPROVED = True`): tekrar push → çıktıda `cghd_yolo.zip`, `meta.zip`, `rapor/dogrulama_*.png`.
3. **kaggle-2** (temel eğitim): push → bitince `egitim_ciktilari/` indirilir.
4. **kaggle-3** (1280 deneyi): temel eğitim bittikten sonra push (haftalık GPU kotasını bölmek için sırayla).
5. **Yarım kalırsa:** metadata'daki `kernel_sources` listesine not defterinin kendi adresi eklenir
   (ör. `"KULLANICI/kaggle-2-egitim"`) ve tekrar push yapılır. Not defteri önceki `last.pt`'yi bulup devam eder.

## Elle yapmak gerekirse (yedek yol)
1. kaggle.com → **Create → New Notebook → File → Import Notebook** → .ipynb dosyasını seçin.
2. Sağ panel **Session options**: Accelerator (kaggle-1: **None**, kaggle-2/3: **GPU T4 x2**), **Internet: On**.
3. kaggle-2/3 için: **Input → + Add Input → Notebooks → Your Work → kaggle_1_veri_hazirlama**.
4. **Save Version → Save & Run All (Commit)**. Bitince Output sekmesinden çıktıları indirin.

## Not defteri üreteçleri
kaggle-8, 9 ve 10 elle düzenlenmez: `python kaggle/<klasör>/olustur.py` güncel `src/` dosyalarını not defterine gömer.
`--deneme` ile küçük bir sürüm üretilir (birkaç görüntü, 1 dönem); önce bu çalıştırılıp hata olmadığı görülür.
kaggle-10, kernel-metadata'da kaggle-9 girdisi yoksa yön modelisiz çalışır (roller varsayılan; karşılaştırma ölçümü).
