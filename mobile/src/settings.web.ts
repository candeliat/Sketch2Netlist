// Web sürümü: sunucu adresini tarayıcının localStorage'ında saklar.
// Neden ayrı dosya: expo-file-system'in belge klasörü tarayıcıda yok; Expo ".web.ts" dosyasını web'de otomatik seçer.

// Web'de sunucu genelde aynı bilgisayarda çalışır. Neden 8000: sunucu uvicorn ile bu portta başlatılıyor (server/api.py).
export const DEFAULT_SERVER_URL = 'http://localhost:8000';
const STORAGE_KEY = 'sunucu_adresi';

/** Kayıtlı adresi okur; yoksa varsayılan adresi döndürür. */
export async function loadServerUrl(): Promise<string> {
  return (localStorage.getItem(STORAGE_KEY) ?? '').trim() || DEFAULT_SERVER_URL;
}

/** Adresi sondaki "/" olmadan kaydeder ve temizlenmiş hâlini döndürür. */
export function saveServerUrl(url: string): string {
  const clean = url.trim().replace(/\/+$/, '');
  localStorage.setItem(STORAGE_KEY, clean);
  return clean;
}
