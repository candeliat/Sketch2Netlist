"""CGHD zip'inden (5 GB) yalnız istenen dosyaları indirir: HTTP aralık isteği ile, tamamını indirmeden."""
import http.client
import io
import struct
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ZIP_URL = "https://zenodo.org/api/records/17469897/files/cghd-zenodo-16.zip/content"
ZIP_SIZE = 4876870577
MAX_TRIES = 10       # Neden: Zenodo yoğunken 429/5xx dönüyor veya bağlantıyı yarıda kesiyor (Aşama 3'te görüldü).
MAX_WAIT_S = 60
THREADS = 3          # Neden az: Zenodo'nun istek sınırını zorlamamak için.
LOCAL_HEADER = 30    # Zip yerel başlığının sabit kısmı (bayt).
HEADER_MARGIN = 1024 # Başlıktaki ad ve ek alanlar için pay.
RETRY_ERRORS = (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError)


def get_range(start, end):
    """[start, end] bayt aralığını indirir; geçici hatada artan sürelerle bekleyip yeniden dener."""
    for attempt in range(MAX_TRIES):
        try:
            req = urllib.request.Request(ZIP_URL, headers={"Range": f"bytes={start}-{end}", "User-Agent": "python"})
            with urllib.request.urlopen(req, timeout=120) as res:
                if res.status != 206:
                    raise RuntimeError(f"Sunucu aralık isteğini desteklemedi: {res.status}")
                data = res.read()
            if len(data) == end - start + 1:
                return data
        except RETRY_ERRORS:
            pass
        time.sleep(min(MAX_WAIT_S, 2 ** attempt))
    raise RuntimeError(f"İndirilemedi: {start}-{end}")


class RemoteZip(io.RawIOBase):
    """zipfile dosya listesini okuyabilsin diye seek/read çağrılarını aralık isteğine çevirir (zipfile bu arayüzü ister)."""
    pos = 0

    def seekable(self):
        """zipfile konum değiştirebildiğimizi bilsin."""
        return True

    def readable(self):
        """Dosya okunabilir."""
        return True

    def tell(self):
        """Şu anki konum (bayt)."""
        return self.pos

    def seek(self, offset, whence=0):
        """Konumu değiştirir; ağ isteği yapmaz. Çıktı: yeni konum."""
        self.pos = {0: offset, 1: self.pos + offset, 2: ZIP_SIZE + offset}[whence]
        return self.pos

    def readinto(self, buffer):
        """Tampon kadar baytı aralık isteğiyle okuyup tampona yazar. Çıktı: okunan bayt sayısı."""
        n = min(len(buffer), ZIP_SIZE - self.pos)
        if n <= 0:
            return 0
        buffer[:n] = get_range(self.pos, self.pos + n - 1)
        self.pos += n
        return n


def fetch(info, out_dir):
    """Tek dosyayı tek istekle indirir, açar, CRC ile doğrular ve out_dir altına yazar."""
    path = Path(out_dir) / info.filename
    if path.exists():
        return
    end = min(info.header_offset + LOCAL_HEADER + HEADER_MARGIN + info.compress_size, ZIP_SIZE) - 1
    raw = get_range(info.header_offset, end)
    name_len, extra_len = struct.unpack("<HH", raw[26:30])
    begin = LOCAL_HEADER + name_len + extra_len
    data = raw[begin:begin + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    if zlib.crc32(data) != info.CRC:
        raise RuntimeError(f"CRC uyuşmuyor: {info.filename}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def download(names, out_dir):
    """names listesindeki dosyaları indirir. Çıktı: indirilen toplam bayt."""
    infos = {i.filename: i for i in zipfile.ZipFile(io.BufferedReader(RemoteZip(), 1 << 20)).infolist()}
    wanted = [infos[n] for n in names]
    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(lambda info: fetch(info, out_dir), wanted))
    return sum(i.file_size for i in wanted)
