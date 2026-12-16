// Web sürümü: sürükle-bırak yükleme alanı ve bilgisayar kamerasıyla çekme alanı.
// Neden ayrı dosya: tarayıcıda dosya seçici ve kamera (getUserMedia) farklı çalışır; Expo ".web.tsx" dosyasını web'de seçer.
import { useEffect, useRef, useState } from 'react';
import { Pressable, Text, View } from 'react-native';
import { PhotoInputProps, styles } from './photoInputShared';

// Çekilen karenin JPEG kalitesi. Neden 0.9: kamera görüntüsü zaten sıkıştırılmış; daha düşüğü ince çizgileri bulanıklaştırıyor.
const CAPTURE_JPEG_QUALITY = 0.9;
// İstenen kamera çözünürlüğü. Neden 1920: model 1280'de çalışıyor; daha azında küçük yazılar okunmuyor.
const CAMERA_IDEAL_WIDTH = 1920;
// iPhone fotoğraf uzantıları. Neden ayrıca: Windows'ta tarayıcı bu dosyaların türünü boş bırakıyor, image/* süzgecine takılıyorlar.
const HEIC_NAME = /\.hei[cf]$/i;

/** İki alan: dosya bırakılabilen/seçilebilen yükleme alanı ve canlı kamera görüntüsüyle çekme alanı. */
export function PhotoInput({ onPhoto, onError, disabled }: PhotoInputProps) {
  const [cameraOpen, setCameraOpen] = useState(false);
  return (
    <View style={{ gap: 8 }}>
      <View style={styles.row}>
        <UploadArea onPhoto={onPhoto} disabled={disabled} />
        <Pressable onPress={() => setCameraOpen(!cameraOpen)} disabled={disabled}
          style={[styles.area, disabled && styles.disabled]}>
          <Text style={styles.title}>Fotoğraf çek</Text>
          <Text style={styles.hint}>{cameraOpen ? 'Kamerayı kapat' : 'Bilgisayar kamerasını aç'}</Text>
        </Pressable>
      </View>
      {cameraOpen && (
        <CameraArea onPhoto={(uri) => { setCameraOpen(false); onPhoto(uri); }} onError={onError} />
      )}
    </View>
  );
}

/** Dosya bırakma ya da tıklayıp seçme alanı. Seçilen dosya için tarayıcıda geçici bir adres (blob:) üretir. */
function UploadArea({ onPhoto, disabled }: { onPhoto: (uri: string) => void; disabled?: boolean }) {
  const [hover, setHover] = useState(false);
  const take = (file?: File) => file && (file.type.startsWith('image/') || HEIC_NAME.test(file.name)) && onPhoto(URL.createObjectURL(file));
  return (
    <label style={{ flex: 1, display: 'flex', opacity: disabled ? 0.5 : 1, cursor: 'pointer' }}
      onDragOver={(e) => { e.preventDefault(); setHover(true); }} onDragLeave={() => setHover(false)}
      onDrop={(e) => { e.preventDefault(); setHover(false); if (!disabled) take(e.dataTransfer.files[0]); }}>
      <View style={[styles.area, hover && { backgroundColor: '#dbeafe' }]}>
        <Text style={styles.title}>Fotoğraf yükle</Text>
        <Text style={styles.hint}>Dosyayı buraya bırakın ya da tıklayıp seçin</Text>
      </View>
      <input type="file" accept="image/*,.heic,.heif" disabled={disabled} style={{ display: 'none' }} aria-label="Fotoğraf dosyası"
        onChange={(e) => { take(e.target.files?.[0]); e.target.value = ''; }} />
    </label>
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
      <video ref={video} autoPlay playsInline muted style={{ width: '100%', borderRadius: 10, background: '#000' }} />
      <Pressable onPress={capture} style={[styles.area, { minHeight: 44 }]}>
        <Text style={styles.title}>Çek</Text>
      </Pressable>
    </View>
  );
}
