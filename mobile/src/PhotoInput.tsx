// Telefon sürümü: fotoğraf yükleme (galeri) ve fotoğraf çekme (kamera) alanları.
// Web sürümü PhotoInput.web.tsx'te (sürükle-bırak ve web kamerası).
import { Pressable, Text, View } from 'react-native';
import * as ImagePicker from 'expo-image-picker';
import { PhotoInputProps, styles } from './photoInputShared';

// Kamera/galeri sıkıştırma kalitesi. Neden 0.8: küçük junction/crossover noktaları korunuyor,
// dosya boyutu ise Wi-Fi'da hızlı gidecek kadar küçülüyor.
const PICK_QUALITY = 0.8;

/** İki alan: "Fotoğraf yükle" galeriyi, "Fotoğraf çek" kamerayı açar. Seçilen fotoğrafın adresini onPhoto'ya verir. */
export function PhotoInput({ onPhoto, onError, disabled, compact }: PhotoInputProps) {
  async function pick(source: 'camera' | 'library') {
    if (source === 'camera') {
      const perm = await ImagePicker.requestCameraPermissionsAsync();
      if (!perm.granted) return onError('Kamera izni verilmedi.');
    }
    const options = { mediaTypes: ['images'] as ImagePicker.MediaType[], quality: PICK_QUALITY };
    const picked = source === 'camera'
      ? await ImagePicker.launchCameraAsync(options)
      : await ImagePicker.launchImageLibraryAsync(options);
    if (!picked.canceled) onPhoto(picked.assets[0].uri);
  }

  return (
    <View style={styles.row}>
      <Area title="Fotoğraf yükle" hint="Galeriden seç" onPress={() => pick('library')} disabled={disabled} compact={compact} />
      <Area title="Fotoğraf çek" hint="Kamerayı aç" onPress={() => pick('camera')} disabled={disabled} compact={compact} />
    </View>
  );
}

function Area(props: { title: string; hint: string; onPress: () => void; disabled?: boolean; compact?: boolean }) {
  return (
    <Pressable onPress={props.onPress} disabled={props.disabled} accessibilityRole="button"
      style={[styles.area, props.compact && styles.compact, props.disabled && styles.disabled]}>
      <Text style={styles.title}>{props.title}</Text>
      <Text style={styles.hint}>{props.hint}</Text>
    </Pressable>
  );
}
