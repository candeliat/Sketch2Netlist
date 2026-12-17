// Ortak renkler, yazı tipi ve ölçüler. Neden tek dosya: aynı renk her ekranda aynı anlama gelsin.
import { Platform } from 'react-native';

// Fikir: mühendislik hesap defteri. Kâğıt açık yeşil ve kareli, işlem yapılan her şey tükenmez kalem mavisi.
export const colors = {
  page: '#ffffff', paper: '#eaf2e3', grid: '#cbdcbe', line: '#d5ddd0',
  text: '#1d2a22', muted: '#56645b', pen: '#1c3f94', penSoft: '#e8edf8',
  ok: '#1f6b3a', warning: '#7a4b00', warningSoft: '#fdf3dc', error: '#b3261e',
};
// Başlık ve düğme yazısı. Neden Bahnschrift: teknik resim yazısı (DIN) ve Windows'ta kurulu; yoksa sistem yazısı kullanılır.
export const headingFont = Platform.OS === 'web' ? 'Bahnschrift, "DIN Alternate", "Segoe UI", sans-serif' : undefined;
export const codeFont = Platform.OS === 'web' ? 'Consolas, Menlo, monospace' : Platform.OS === 'ios' ? 'Menlo' : 'monospace';

// İçerik bundan geniş olmaz (px). Neden: çok geniş ekranda liste satırının adı ile değeri birbirinden kopuyor.
export const MAX_CONTENT_WIDTH = 1240;
// Bu genişlikten (px) sonra görsel ile liste yan yana durur; altında ikisi de okunmayacak kadar küçülüyor.
export const WIDE_SCREEN = 800;
export const PADDING = 16;
export const GAP = 24;
// Sonuç görsellerinin en büyük yüksekliği (px). Neden: dikey fotoğraf kaydırmadan ekrana sığsın.
export const MAX_IMAGE_HEIGHT = 560;
