# circuit-digitization'dan alınan kod (hazır / uyarlanmış katman)

- Kaynak: https://github.com/boscochanam/circuit-digitization
- Commit: 1272046f47261d027a37d0ac761463041eef8ba7 (09.12.2026)
- Lisans: MIT (`LICENSE.txt`, telif: MEDAL Research Group). Dosyalar DEĞİŞTİRİLMEDEN kopyalandı.
- Ne için: tel parçalarını çıkarma (`benchmark/experiment_harness.py`, best_candidate_v4), uçları elemanlara bağlama
  (`core/join_strategies.py`, `scale_completion`), CGHD maske+poligonlarından referans bağlantı üretme
  (`benchmark/revision2/cghd_ref.py`). Projede kullanımı `src/wires.py` üzerinden.
- Alınmayanlar: YOLO-OBB modelleri, OCR, arayüz, VLM (büyük dil/görüntü modeli) araçları ve deney betikleri.
- Alınan dosya sayısı: 36 + LICENSE.txt + boş paket dosyaları (`__init__.py`).

## Güvenlik denetimi (11.12.2026, kopyalamadan önce)
- İçe aktarmalar yalnız standart kitaplık, numpy, opencv, scipy, scikit-image, scikit-learn, pydantic, PIL.
- Aranan ve BULUNMAYAN kalıplar: subprocess, os.system/popen, exec/eval, importlib/__import__, pickle/marshal, ağ erişimi
  (socket, requests, urllib, http), base64, dosya silme (rmtree/unlink/remove), ctypes.
- Görünmez / yön değiştiren Unicode karakter: 0. 250 karakterden uzun tek satır bir ayar listesi (zararsız).
- Dosya yazan yerler yalnız komut satırından çalıştırılan deney fonksiyonlarında (sonuç JSON'u, görsel); projede çağrılmıyor.
- Kod yalnız okundu; asıl depodaki hiçbir betik çalıştırılmadı.
