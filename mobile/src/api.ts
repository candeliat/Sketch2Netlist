// Dizüstündeki FastAPI sunucusuyla konuşan fonksiyonlar (server/api.py).
// Neden expo/fetch + expo-file-system File: SDK 58 belgesinin önerdiği dosya yükleme yolu bu.
import { fetch } from 'expo/fetch';
import { File } from 'expo-file-system';
import { Platform } from 'react-native';

// Tespit isteği için bekleme süresi. Neden 60 sn: CPU'da ilk istek modeli yüklerken 10-20 sn sürebilir.
const DETECT_TIMEOUT_MS = 60_000;
// Değer okuma için bekleme süresi. Neden 5 dk: OCR işlemcide yazı başına ~0,5 sn; 100 yazılık şema birkaç dakika sürebilir.
const VALUES_TIMEOUT_MS = 300_000;
// Tel bağlantıları için bekleme süresi. Neden 3 dk: 12 MP fotoğrafta işlemcide ~30 sn (eşikleme ~12 sn), ilk istekte ~50 sn;
// yavaş bilgisayarda bunun birkaç katı.
const CONNECTIONS_TIMEOUT_MS = 180_000;
// Netlist için bekleme süresi. Neden 5 dk: tel çıkarma + OCR birlikte; işlemcide ilk istekte modeller de yükleniyor.
const NETLIST_TIMEOUT_MS = 300_000;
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

export type ReadText = { kutu: number[]; metin: string; guven: number };

export type ValueRow = {
  no: number; sinif: string; kutu: number[]; ad: string | null; deger: string | null; yazilar: ReadText[];
};

export type ValuesResponse = {
  elemanlar: ValueRow[];
  baglanmayan: string[];
  yazi_sayisi: number;
  bos_eleman: number;
  sure_ms: number;
  boyut: [number, number];
  gorsel_jpeg_base64: string;
};

export type NetElement = { no: number; sinif: string; kutu: number[]; sira: number };

export type Net = { no: number; elemanlar: number[]; renk: string };

export type ConnectionsResponse = {
  elemanlar: NetElement[];
  dugumler: Net[];
  baglanmayan_uc: number;
  sure_ms: number;
  boyut: [number, number];
  gorsel_jpeg_base64: string;
};

export type NetlistElement = {
  ad: string; sinif: string; deger: string | null; deger_kaynagi: string | null; uclar: Record<string, string>; uyarilar: string[];
};

export type BomRow = { ad: string; sinif: string; deger: string; deger_kaynagi: string };

export type EditElement = {
  no: number; sinif: string; kutu: number[]; ad: string | null; deger: string | null; deger_kaynagi: string | null;
  cevrilebilir: boolean;
};

export type PinPoint = { eleman: number; x: number; y: number };

export type EditPin = PinPoint & { dugum: number | null; renk: string | null };

/** Düzeltme ekranının verisi; "kimlik" sunucudaki analizi gösterir (fotoğraf yeniden gönderilmesin diye). */
export type EditInfo = { kimlik: string; boyut: [number, number]; siniflar: string[]; elemanlar: EditElement[]; uclar: EditPin[] };

export type Correction =
  | { tur: 'sinif'; eleman: number; sinif: string }
  | { tur: 'deger'; eleman: number; deger: string }
  | { tur: 'cevir'; eleman: number }
  | { tur: 'bagla'; a: PinPoint; b: PinPoint }
  | { tur: 'ayir'; a: PinPoint };

export type NetlistResponse = {
  duzenle: EditInfo;
  falstad: string | null;
  falstad_adresi: string | null;
  spice: string;
  malzeme: BomRow[];
  elemanlar: NetlistElement[];
  atlananlar: { no: number; sinif: string }[];
  uyarilar: string[];
  ngspice: { durum: string; gunluk: string };
  orijinal_jpeg_base64: string;
  sema_png_base64: string | null;
  sema_boyut: [number, number] | null;
  sure_ms: number;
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

/** Fotoğrafı sunucuya gönderir, tespit sonucunu döndürür. */
export function detectImage(baseUrl: string, imageUri: string): Promise<DetectResponse> {
  return upload(`${baseUrl}/tespit`, imageUri, DETECT_TIMEOUT_MS);
}

/** Fotoğrafı sunucuya gönderir; yazıların okunup elemanlara bağlanmış hâlini döndürür. */
export function readValues(baseUrl: string, imageUri: string): Promise<ValuesResponse> {
  return upload(`${baseUrl}/degerler`, imageUri, VALUES_TIMEOUT_MS);
}

/** Fotoğrafı sunucuya gönderir; tel bağlantılarını (hangi elemanlar aynı düğümde) döndürür. */
export function readConnections(baseUrl: string, imageUri: string): Promise<ConnectionsResponse> {
  return upload(`${baseUrl}/baglantilar`, imageUri, CONNECTIONS_TIMEOUT_MS);
}

/** Fotoğrafı sunucuya gönderir; SPICE netlistini, malzeme listesini ve ngspice denetimini döndürür. */
export function readNetlist(baseUrl: string, imageUri: string): Promise<NetlistResponse> {
  return upload(`${baseUrl}/netlist`, imageUri, NETLIST_TIMEOUT_MS);
}

/** Elle düzeltmelerin tamamını gönderir; yenilenmiş netlisti ve şemayı döndürür. */
export function correctNetlist(baseUrl: string, kimlik: string, duzeltmeler: Correction[]): Promise<NetlistResponse> {
  const body = JSON.stringify({ kimlik, duzeltmeler });
  return request(`${baseUrl}/duzelt`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body }, CONNECTIONS_TIMEOUT_MS);
}

/** Fotoğrafı form verisi olarak yükler. Alan adı "file" sunucudaki parametreyle aynı olmalı. */
async function upload(url: string, imageUri: string, timeoutMs: number) {
  const form = new FormData();
  if (Platform.OS === 'web') {
    // Neden: tarayıcıda fotoğraf bir blob: adresi; expo-file-system orada çalışmıyor, dosyayı blob olarak eklemek gerekiyor.
    form.append('file', await (await globalThis.fetch(imageUri)).blob(), 'foto.jpg');
  } else {
    form.append('file', new File(imageUri) as any);
  }
  return request(url, { method: 'POST', body: form }, timeoutMs);
}
