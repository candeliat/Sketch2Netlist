// Web sürümü: sürükle-bırak yükleme alanı ve bilgisayar kamerasıyla çekme alanı.
// Neden ayrı dosya: tarayıcıda dosya seçici ve kamera (getUserMedia) farklı çalışır; Expo ".web.tsx" dosyasını web'de seçer.
import { CSSProperties, useEffect, useRef, useState } from 'react';
import { Text, View } from 'react-native';
import { PhotoInputProps, styles } from './photoInputShared';
import { colors } from './theme';
import { Button } from './ui';

// Çekilen karenin JPEG kalitesi. Neden 0.9: kamera görüntüsü zaten sıkıştırılmış; daha düşüğü ince çizgileri bulanıklaştırıyor.
const CAPTURE_JPEG_QUALITY = 0.9;
// İstenen kamera çözünürlüğü. Neden 1920: model 1280'de çalışıyor; daha azında küçük yazılar okunmuyor.
const CAMERA_IDEAL_WIDTH = 1920;
// iPhone fotoğraf uzantıları. Neden ayrıca: Windows'ta tarayıcı bu dosyaların türünü boş bırakıyor, image/* süzgecine takılıyorlar.
const HEIC_NAME = /\.hei[cf]$/i;

// Yükleme alanı kareli defter kâğıdı gibi görünür: 16 px aralıklı ince çizgiler.
const UPLOAD_STYLE: CSSProperties = {
  position: 'relative', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 12,
  boxSizing: 'border-box', padding: 16, borderRadius: 6, border: `1px solid ${colors.grid}`, outlineOffset: 2,
  backgroundImage: `linear-gradient(${colors.grid} 1px, transparent 1px), linear-gradient(90deg, ${colors.grid} 1px, transparent 1px)`,
  backgroundSize: '16px 16px', backgroundPosition: 'center',
};

/** Yükleme alanı ve kamera düğmesi: dosya seçilir, bırakılır ya da canlı kameradan çekilir. */
export function PhotoInput({ onPhoto, onError, disabled, compact }: PhotoInputProps) {
  const [cameraOpen, setCameraOpen] = useState(false);
  return (
    <View style={{ gap: 12 }}>
      <View style={compact ? { flexDirection: 'row', alignItems: 'center', gap: 12 } : { gap: 12, alignItems: 'flex-start' }}>
        <UploadArea onPhoto={onPhoto} disabled={disabled} compact={compact} />
        <Button kind="plain" title={cameraOpen ? 'Kamerayı kapat' : 'Kamerayla çek'} disabled={disabled}
          onPress={() => setCameraOpen(!cameraOpen)} />
      </View>
      {cameraOpen && (
        <CameraArea onPhoto={(uri) => { setCameraOpen(false); onPhoto(uri); }} onError={onError} />
      )}
    </View>
  );
}

/** Dosya bırakma ya da tıklayıp seçme alanı. Seçilen dosya için tarayıcıda geçici bir adres (blob:) üretir. */
function UploadArea({ onPhoto, disabled, compact }: { onPhoto: (uri: string) => void; disabled?: boolean; compact?: boolean }) {
  const [hover, setHover] = useState(false);
  const [focus, setFocus] = useState(false);  // dosya kutusu gizli; klavyeyle gelindiği, alanın çerçevesinden görülsün
  const take = (file?: File) => file && (file.type.startsWith('image/') || HEIC_NAME.test(file.name)) && onPhoto(URL.createObjectURL(file));
  const paper = hover ? colors.penSoft : colors.paper;
  return (
    <label style={{ ...UPLOAD_STYLE, minHeight: compact ? 72 : 260, ...(compact ? { flex: 1 } : { width: '100%' }), backgroundColor: paper, opacity: disabled ? 0.5 : 1,
      cursor: disabled ? 'default' : 'pointer', outline: focus ? `3px solid ${colors.pen}` : 'none' }}
      onDragOver={(e) => { e.preventDefault(); setHover(true); }} onDragLeave={() => setHover(false)}
      onDrop={(e) => { e.preventDefault(); setHover(false); if (!disabled) take(e.dataTransfer.files[0]); }}>
      {!compact && <SketchToSymbol />}
      <View style={{ backgroundColor: paper, paddingHorizontal: 12, paddingVertical: 4 }}>
        <Text style={styles.title}>{compact ? 'Başka fotoğraf seç' : 'Devre fotoğrafını seç'}</Text>
        {!compact && <Text style={styles.hint}>Dosyayı buraya da bırakabilirsiniz</Text>}
      </View>
      <input type="file" accept="image/*,.heic,.heif" disabled={disabled} aria-label="Fotoğraf dosyası"
        style={{ position: 'absolute', width: 1, height: 1, opacity: 0 }}
        onFocus={(e) => setFocus(e.target.matches(':focus-visible'))} onBlur={() => setFocus(false)}
        onChange={(e) => { take(e.target.files?.[0]); e.target.value = ''; }} />
    </label>
  );
}

/** Programın yaptığı iş tek çizgide: soldaki elle çizilmiş direnç, aynı tel üzerinde düzgün sembole dönüşür. */
function SketchToSymbol() {
  const pen = { fill: 'none', stroke: colors.pen, strokeLinecap: 'round', strokeLinejoin: 'round' } as const;
  return (
    <svg viewBox="0 0 480 96" width="100%" style={{ maxWidth: 480 }} aria-hidden="true">
      <path {...pen} strokeWidth={2.6}
        d="M6 51 C22 47 38 52 60 49 L69 30 L80 69 L93 27 L103 72 L117 31 L127 67 L136 47 C158 51 186 45 216 49 C226 50 234 48 240 48" />
      <path {...pen} strokeWidth={2} d="M240 48 H330 L336 32 L348 64 L360 32 L372 64 L384 32 L396 64 L402 48 H474" />
      <circle cx={240} cy={48} r={4} fill={colors.pen} />
    </svg>
  );
}

/** Canlı kamera görüntüsü ve "Çek" düğmesi. Kare, video çözünürlüğünde tuvale çizilip JPEG olarak alınır. */
function CameraArea({ onPhoto, onError }: { onPhoto: (uri: string) => void; onError: (m: string) => void }) {
  const video = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    let stream: MediaStream | null = null;
    navigator.mediaDevices?.getUserMedia({ video: { width: { ideal: CAMERA_IDEAL_WIDTH }, facingMode: 'environment' } })
      .then((s) => { stream = s; if (video.current) video.current.srcObject = s; })
      .catch((e) => onError(`Kamera açılamadı: ${e.message}`));
    return () => stream?.getTracks().forEach((t) => t.stop());  // Neden: alan kapanınca kamera ışığı da sönsün.
  }, []);

  function capture() {
    const v = video.current;
    if (!v || !v.videoWidth) return onError('Kamera henüz hazır değil.');
    const canvas = document.createElement('canvas');
    canvas.width = v.videoWidth;
    canvas.height = v.videoHeight;
    canvas.getContext('2d')!.drawImage(v, 0, 0);
    canvas.toBlob((blob) => blob && onPhoto(URL.createObjectURL(blob)), 'image/jpeg', CAPTURE_JPEG_QUALITY);
  }

  return (
    <View style={{ gap: 8 }}>
      <video ref={video} autoPlay playsInline muted style={{ width: '100%', borderRadius: 6, background: '#000' }} />
      <View style={{ alignItems: 'flex-start' }}><Button title="Fotoğrafı çek" onPress={capture} /></View>
    </View>
  );
}
