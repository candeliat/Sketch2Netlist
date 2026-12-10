// Sunucu adresini telefonda saklar; uygulama her açıldığında yeniden yazmak gerekmesin.
// Neden dosya: expo-file-system zaten yüklü, ayrıca depolama kütüphanesi eklemeye gerek yok.
import { File, Paths } from 'expo-file-system';

// Örnek adres. Neden 8000: sunucu uvicorn ile bu portta başlatılıyor (server/api.py).
export const DEFAULT_SERVER_URL = 'http://192.168.1.100:8000';
const SETTINGS_FILE_NAME = 'sunucu_adresi.txt';

function settingsFile() {
  return new File(Paths.document, SETTINGS_FILE_NAME);
}

/** Kayıtlı adresi okur; yoksa örnek adresi döndürür. */
export async function loadServerUrl(): Promise<string> {
  const file = settingsFile();
  if (!file.exists) return DEFAULT_SERVER_URL;
  return (await file.text()).trim() || DEFAULT_SERVER_URL;
}

/** Adresi sondaki "/" olmadan kaydeder ve temizlenmiş hâlini döndürür. */
export function saveServerUrl(url: string): string {
  const clean = url.trim().replace(/\/+$/, '');
  const file = settingsFile();
  if (!file.exists) file.create();
  file.write(clean);
  return clean;
}
