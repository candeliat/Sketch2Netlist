// Ana ekran: fotoğraf çek/seç → dizüstündeki sunucuya gönder → bulunan elemanları göster.
// Yeni aşamalar bittikçe (bağlantı çıkarımı, OCR, netlist) bu ekrana sekme eklenecek.
import { useEffect, useState } from 'react';
import {
  ActivityIndicator, Image, Pressable, ScrollView, StyleSheet, Text, TextInput,
  useWindowDimensions, View,
} from 'react-native';
import { StatusBar } from 'expo-status-bar';
import * as ImagePicker from 'expo-image-picker';
import { checkHealth, detectImage, DetectResponse } from './src/api';
import { loadServerUrl, saveServerUrl } from './src/settings';

// Kamera/galeri sıkıştırma kalitesi. Neden 0.8: küçük junction/crossover noktaları korunuyor,
// dosya boyutu ise Wi-Fi'da hızlı gidecek kadar küçülüyor.
const PICK_QUALITY = 0.8;
// Ekran kenar boşluğu (px).
const PADDING = 16;

type Status = { kind: 'idle' | 'ok' | 'error'; text: string };

export default function App() {
  const [serverUrl, setServerUrl] = useState('');
  const [status, setStatus] = useState<Status>({ kind: 'idle', text: '' });
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<DetectResponse | null>(null);
  const { width } = useWindowDimensions();

  useEffect(() => { loadServerUrl().then(setServerUrl); }, []);

  async function testConnection() {
    const url = saveServerUrl(serverUrl);
    setServerUrl(url);
    try {
      const h = await checkHealth(url);
      setStatus(h.model_var
        ? { kind: 'ok', text: `Bağlandı, model hazır (${h.model}).` }
        : { kind: 'error', text: 'Sunucu çalışıyor ama model dosyası (best.pt) henüz yok.' });
    } catch (e: any) {
      setStatus({ kind: 'error', text: `Bağlanılamadı: ${e.message}` });
    }
  }

  async function pick(source: 'camera' | 'library') {
    if (source === 'camera') {
      const perm = await ImagePicker.requestCameraPermissionsAsync();
      if (!perm.granted) return setStatus({ kind: 'error', text: 'Kamera izni verilmedi.' });
    }
    const options = { mediaTypes: ['images'] as ImagePicker.MediaType[], quality: PICK_QUALITY };
    const picked = source === 'camera'
      ? await ImagePicker.launchCameraAsync(options)
      : await ImagePicker.launchImageLibraryAsync(options);
    if (picked.canceled) return;
    await send(picked.assets[0].uri);
  }

  async function send(uri: string) {
    setBusy(true);
    setResult(null);
    setStatus({ kind: 'idle', text: 'Sunucuya gönderiliyor...' });
    try {
      const r = await detectImage(saveServerUrl(serverUrl), uri);
      setResult(r);
      setStatus({ kind: 'ok', text: `${r.toplam} eleman bulundu (${r.sure_ms} ms).` });
    } catch (e: any) {
      setStatus({ kind: 'error', text: e.message });
    } finally {
      setBusy(false);
    }
  }

  const imageWidth = width - 2 * PADDING;
  return (
    <View style={styles.screen}>
      <StatusBar style="dark" />
      <ScrollView contentContainerStyle={styles.content}>
        <Text style={styles.title}>Devre Şeması Tespiti</Text>

        <Text style={styles.label}>Sunucu adresi (dizüstü, aynı Wi-Fi)</Text>
        <View style={styles.row}>
          <TextInput style={styles.input} value={serverUrl} onChangeText={setServerUrl}
            autoCapitalize="none" autoCorrect={false} keyboardType="url" />
          <Button title="Test" onPress={testConnection} small />
        </View>

        <View style={styles.row}>
          <Button title="Fotoğraf çek" onPress={() => pick('camera')} disabled={busy} />
          <Button title="Galeriden seç" onPress={() => pick('library')} disabled={busy} />
        </View>

        {busy && <ActivityIndicator size="large" style={styles.spacer} />}
        {status.text !== '' && (
          <Text style={[styles.status, status.kind === 'error' && styles.error]}>{status.text}</Text>
        )}

        {result && <ResultView result={result} imageWidth={imageWidth} />}
      </ScrollView>
    </View>
  );
}

/** Kutulu görsel ve sınıf başına eleman sayıları. */
function ResultView({ result, imageWidth }: { result: DetectResponse; imageWidth: number }) {
  const [w, h] = result.boyut;
  return (
    <View>
      <Image source={{ uri: `data:image/jpeg;base64,${result.gorsel_jpeg_base64}` }}
        style={{ width: imageWidth, height: (imageWidth * h) / w }} resizeMode="contain" />
      <Text style={styles.subtitle}>Bulunan elemanlar</Text>
      {Object.entries(result.sinif_sayilari).map(([name, count]) => (
        <View key={name} style={styles.countRow}>
          <Text>{name}</Text>
          <Text style={styles.count}>{count}</Text>
        </View>
      ))}
    </View>
  );
}

function Button(props: { title: string; onPress: () => void; disabled?: boolean; small?: boolean }) {
  return (
    <Pressable onPress={props.onPress} disabled={props.disabled}
      style={[styles.button, props.small && styles.buttonSmall, props.disabled && styles.buttonDisabled]}>
      <Text style={styles.buttonText}>{props.title}</Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: '#fff' },
  content: { padding: PADDING, paddingTop: 48, gap: 12 },
  title: { fontSize: 22, fontWeight: '700' },
  subtitle: { fontSize: 17, fontWeight: '600', marginTop: 12, marginBottom: 4 },
  label: { color: '#555' },
  row: { flexDirection: 'row', gap: 8 },
  input: { flex: 1, borderWidth: 1, borderColor: '#ccc', borderRadius: 8, paddingHorizontal: 10, height: 44 },
  button: { flex: 1, backgroundColor: '#1f6feb', borderRadius: 8, height: 44, justifyContent: 'center' },
  buttonSmall: { flex: 0, paddingHorizontal: 16 },
  buttonDisabled: { opacity: 0.5 },
  buttonText: { color: '#fff', textAlign: 'center', fontWeight: '600' },
  status: { color: '#1a7f37' },
  error: { color: '#cf222e' },
  spacer: { marginVertical: 12 },
  countRow: { flexDirection: 'row', justifyContent: 'space-between', paddingVertical: 4,
    borderBottomWidth: StyleSheet.hairlineWidth, borderColor: '#ddd' },
  count: { fontWeight: '600' },
});
