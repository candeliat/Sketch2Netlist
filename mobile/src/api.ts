// Dizüstündeki FastAPI sunucusuyla konuşan fonksiyonlar (server/api.py).
// Neden expo/fetch + expo-file-system File: SDK 58 belgesinin önerdiği dosya yükleme yolu bu.
import { fetch } from 'expo/fetch';
import { File } from 'expo-file-system';

// Tespit isteği için bekleme süresi. Neden 60 sn: CPU'da ilk istek modeli yüklerken 10-20 sn sürebilir.
const DETECT_TIMEOUT_MS = 60_000;
// Bağlantı testi için bekleme süresi. Neden kısa: adres yanlışsa kullanıcı uzun beklemesin.
const HEALTH_TIMEOUT_MS = 5_000;

export type Detection = { sinif: string; guven: number; kutu: number[] };

export type DetectResponse = {
  tespitler: Detection[];
  sinif_sayilari: Record<string, number>;
  toplam: number;
  sure_ms: number;
  boyut: [number, number];
  gorsel_jpeg_base64: string;
};

export type HealthResponse = { durum: string; model_var: boolean; model: string };

/** İsteği belirli sürede bitmezse iptal eder; sunucunun hata mesajını Türkçe olarak fırlatır. */
async function request(url: string, init: RequestInit, timeoutMs: number) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, { ...init, signal: controller.signal } as any);
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body?.detail ?? `Sunucu hatası (${res.status})`);
    return body;
  } catch (e: any) {
    if (e?.name === 'AbortError') throw new Error('Sunucu yanıt vermedi (zaman aşımı).');
    throw e;
  } finally {
    clearTimeout(timer);
  }
}

/** Sunucu ayakta mı ve model yüklü mü diye sorar. */
export function checkHealth(baseUrl: string): Promise<HealthResponse> {
  return request(`${baseUrl}/saglik`, { method: 'GET' }, HEALTH_TIMEOUT_MS);
}

/** Fotoğrafı sunucuya gönderir, tespit sonucunu döndürür. Alan adı "file" sunucudaki parametreyle aynı olmalı. */
export function detectImage(baseUrl: string, imageUri: string): Promise<DetectResponse> {
  const form = new FormData();
  form.append('file', new File(imageUri) as any);
  return request(`${baseUrl}/tespit`, { method: 'POST', body: form }, DETECT_TIMEOUT_MS);
}
