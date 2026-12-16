// Ana ekran: fotoğraf çek/seç → dizüstündeki sunucuya gönder → bulunan elemanları göster.
// Sekmeler: Elemanlar (Aşama 4, tespit), Değerler (Aşama 5, OCR), Bağlantılar (Aşama 6, teller) ve Netlist (Aşama 7, SPICE).
import { useEffect, useState } from 'react';
import {
  ActivityIndicator, Image, Linking, Platform, Pressable, ScrollView, StyleSheet, Text, TextInput,
  useWindowDimensions, View,
} from 'react-native';
import { StatusBar } from 'expo-status-bar';
import { PhotoInput } from './src/PhotoInput';
import { EditView } from './src/EditView';
import {
  checkHealth, ConnectionsResponse, Correction, correctNetlist, detectImage, DetectResponse, NetlistResponse, readConnections, readNetlist, readValues,
  ValuesResponse,
} from './src/api';
import { loadServerUrl, saveServerUrl } from './src/settings';

// Ekran kenar boşluğu (px).
const PADDING = 16;
// Orijinal ile temiz şema bu genişlikten (px) sonra yan yana durur; altında iki görsel de okunmayacak kadar küçülüyor.
const WIDE_SCREEN = 800;
const COMPARE_GAP = 16;
// Karşılaştırma görsellerinin en büyük yüksekliği (px). Neden: ikisi birden kaydırmadan ekrana sığsın.
const MAX_COMPARE_HEIGHT = 560;

type Status = { kind: 'idle' | 'ok' | 'error'; text: string };
type Tab = 'elemanlar' | 'degerler' | 'baglantilar' | 'netlist';
const TABS: { key: Tab; title: string }[] = [
  { key: 'elemanlar', title: 'Elemanlar' }, { key: 'degerler', title: 'Değerler' }, { key: 'baglantilar', title: 'Bağlantılar' },
  { key: 'netlist', title: 'Netlist' },
];

export default function App() {
  const [serverUrl, setServerUrl] = useState('');
  const [status, setStatus] = useState<Status>({ kind: 'idle', text: '' });
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<DetectResponse | null>(null);
  const [values, setValues] = useState<ValuesResponse | null>(null);
  const [connections, setConnections] = useState<ConnectionsResponse | null>(null);
  const [netlist, setNetlist] = useState<NetlistResponse | null>(null);
  const [corrections, setCorrections] = useState<Correction[]>([]);
  const [editError, setEditError] = useState('');
  const [photoUri, setPhotoUri] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>('elemanlar');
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

  async function send(uri: string) {
    setBusy(true);
    setResult(null);
    setValues(null);
    setConnections(null);
    setNetlist(null);
    setPhotoUri(uri);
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

  // Neden ayrı düğme: OCR işlemcide dakikalar sürebilir; yalnız tespit isteyen kullanıcı beklemesin.
  async function loadValues() {
    if (!photoUri) return;
    setBusy(true);
    setStatus({ kind: 'idle', text: 'Yazılar okunuyor (işlemcide birkaç dakika sürebilir)...' });
    try {
      const v = await readValues(saveServerUrl(serverUrl), photoUri);
      setValues(v);
      setStatus({ kind: 'ok', text: `${v.yazi_sayisi} yazı okundu, ${v.elemanlar.length} elemana bağlandı (${v.sure_ms} ms).` });
    } catch (e: any) {
      setStatus({ kind: 'error', text: e.message });
    } finally {
      setBusy(false);
    }
  }

  // Neden ayrı düğme: tel çıkarma büyük fotoğrafta yarım dakika sürebilir; yalnız tespit isteyen kullanıcı beklemesin.
  async function loadConnections() {
    if (!photoUri) return;
    setBusy(true);
    setStatus({ kind: 'idle', text: 'Teller çıkarılıyor (yarım dakika kadar sürebilir)...' });
    try {
      const c = await readConnections(saveServerUrl(serverUrl), photoUri);
      setConnections(c);
      setStatus({ kind: 'ok', text: `${c.dugumler.length} bağlantı düğümü bulundu (${c.sure_ms} ms).` });
    } catch (e: any) {
      setStatus({ kind: 'error', text: e.message });
    } finally {
      setBusy(false);
    }
  }

  // Neden ayrı düğme: netlist tel çıkarma ve OCR'ı birlikte çalıştırır; işlemcide en uzun süren istek bu.
  async function loadNetlist() {
    if (!photoUri) return;
    setBusy(true);
    setStatus({ kind: 'idle', text: 'Netlist çıkarılıyor (teller + değerler + uç rolleri; bir dakika kadar sürebilir)...' });
    try {
      const n = await readNetlist(saveServerUrl(serverUrl), photoUri);
      setNetlist(n);
      setCorrections([]);
      setEditError('');
      setStatus({ kind: 'ok', text: `${n.elemanlar.length} elemanlı netlist hazır (${n.sure_ms} ms).` });
    } catch (e: any) {
      setStatus({ kind: 'error', text: e.message });
    } finally {
      setBusy(false);
    }
  }

  // Düzeltme reddedilirse (ör. anlaşılmayan değer) liste eski hâlinde kalır. Çıktı: kabul edildi mi.
  async function correct(next: Correction[]) {
    if (!netlist) return false;
    setBusy(true);
    setEditError('');
    try {
      setNetlist(await correctNetlist(saveServerUrl(serverUrl), netlist.duzenle.kimlik, next));
      setCorrections(next);
      return true;
    } catch (e: any) {
      setEditError(e.message);
      return false;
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

        <PhotoInput onPhoto={send} onError={(text) => setStatus({ kind: 'error', text })} disabled={busy} />

        {busy && <ActivityIndicator size="large" style={styles.spacer} />}
        {status.text !== '' && (
          <Text style={[styles.status, status.kind === 'error' && styles.error]}>{status.text}</Text>
        )}

        {result && (
          <View style={styles.row}>
            {TABS.map((t) => (
              <Pressable key={t.key} onPress={() => setTab(t.key)} style={[styles.tab, tab === t.key && styles.tabActive]}>
                <Text style={[styles.tabText, tab === t.key && styles.tabTextActive]}>{t.title}</Text>
              </Pressable>
            ))}
          </View>
        )}
        {result && tab === 'elemanlar' && <ResultView result={result} imageWidth={imageWidth} />}
        {result && tab === 'degerler' && !values && (
          <View style={styles.row}>
            <Button title="Değerleri oku" onPress={loadValues} disabled={busy} />
          </View>
        )}
        {values && tab === 'degerler' && <ValuesView values={values} imageWidth={imageWidth} />}
        {result && tab === 'baglantilar' && !connections && (
          <View style={styles.row}>
            <Button title="Bağlantıları çıkar" onPress={loadConnections} disabled={busy} />
          </View>
        )}
        {connections && tab === 'baglantilar' && <ConnectionsView data={connections} imageWidth={imageWidth} />}
        {result && tab === 'netlist' && !netlist && (
          <View style={styles.row}>
            <Button title="Netlist çıkar" onPress={loadNetlist} disabled={busy} />
          </View>
        )}
        {netlist && tab === 'netlist' && (
          <NetlistView data={netlist} imageWidth={imageWidth} imageSize={result?.boyut ?? [1, 1]} corrections={corrections} busy={busy}
            editError={editError} onCorrect={correct} />
        )}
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

/** Okunan ad ve değerler; parantez içinde OCR'ın ham okuması (düzeltme kuralları yanılabilir). */
function ValuesView({ values, imageWidth }: { values: ValuesResponse; imageWidth: number }) {
  const [w, h] = values.boyut;
  return (
    <View>
      <Image source={{ uri: `data:image/jpeg;base64,${values.gorsel_jpeg_base64}` }}
        style={{ width: imageWidth, height: (imageWidth * h) / w }} resizeMode="contain" />
      <Text style={styles.subtitle}>Elemanlar ve değerleri</Text>
      {values.elemanlar.map((row) => (
        <View key={row.no} style={styles.countRow}>
          <Text style={styles.valueName}>{row.no}. {row.ad ?? row.sinif}</Text>
          <View style={styles.valueRight}>
            <Text style={styles.count}>{row.deger ?? '—'}</Text>
            <Text style={styles.raw}>({row.yazilar.map((t) => t.metin).join(', ')})</Text>
          </View>
        </View>
      ))}
      {values.bos_eleman > 0 && (
        <Text style={styles.label}>Yazısı bulunamayan eleman: {values.bos_eleman}</Text>
      )}
      {values.baglanmayan.length > 0 && (
        <Text style={styles.label}>Bağlanmayan yazılar: {values.baglanmayan.join(', ')}</Text>
      )}
    </View>
  );
}

/** Renkli düğüm görseli ve düğüm listesi: her düğümde birbirine telle bağlı elemanların numaraları (görseldeki kırmızı numaralar). */
function ConnectionsView({ data, imageWidth }: { data: ConnectionsResponse; imageWidth: number }) {
  const [w, h] = data.boyut;
  const name = (no: number) => `${no}. ${data.elemanlar.find((e) => e.no === no)?.sinif ?? '?'}`;
  return (
    <View>
      <Image source={{ uri: `data:image/jpeg;base64,${data.gorsel_jpeg_base64}` }}
        style={{ width: imageWidth, height: (imageWidth * h) / w }} resizeMode="contain" />
      <Text style={styles.subtitle}>Düğümler (birbirine bağlı elemanlar)</Text>
      {data.dugumler.map((net) => (
        <View key={net.no} style={styles.netRow}>
          <View style={[styles.netDot, { backgroundColor: net.renk }]} />
          <Text style={styles.valueName}>{net.elemanlar.map(name).join('  —  ')}</Text>
        </View>
      ))}
      {data.dugumler.length === 0 && <Text style={styles.label}>Birden çok elemanı birleştiren düğüm bulunamadı.</Text>}
      {data.baglanmayan_uc > 0 && (
        <Text style={styles.label}>Hiçbir tele bağlanmayan uç (görselde kırmızı nokta): {data.baglanmayan_uc}</Text>
      )}
    </View>
  );
}

// ngspice sonucunun kullanıcıya gösterilen adı.
const SPICE_STATUS: Record<string, string> = {
  basarili: 'ngspice çalışma noktası çözüldü', hatali: 'ngspice hata verdi', zaman_asimi: 'ngspice zaman aşımına uğradı',
  kurulu_degil: 'ngspice sunucuda kurulu değil (denetim yapılmadı)',
};

/** Web'de netlisti .cir dosyası olarak indirir (telefonda metin seçilip kopyalanabilir). */
function downloadSpice(text: string) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([text], { type: 'text/plain' }));
  link.download = 'devre.cir';
  link.click();
  URL.revokeObjectURL(link.href);
}

/** Orijinal fotoğraf ile temiz şema: geniş ekranda yan yana, telefonda alt alta. "?" okunamayan değerdir. */
function CompareView({ schematic, schematicSize, photo, photoSize, width }: {
  schematic: string; schematicSize: [number, number]; photo: string; photoSize: [number, number]; width: number;
}) {
  const wide = width >= WIDE_SCREEN;
  const column = wide ? (width - COMPARE_GAP) / 2 : width;
  const fit = ([w, h]: [number, number]) => ({ width: column, height: Math.min((column * h) / w, MAX_COMPARE_HEIGHT) });
  return (
    <View style={{ flexDirection: wide ? 'row' : 'column', gap: COMPARE_GAP }}>
      <View>
        <Text style={styles.subtitle}>Orijinal</Text>
        <Image source={{ uri: `data:image/jpeg;base64,${photo}` }} style={fit(photoSize)} resizeMode="contain" />
      </View>
      <View>
        <Text style={styles.subtitle}>Temiz şema</Text>
        <Image source={{ uri: `data:image/png;base64,${schematic}` }} style={fit(schematicSize)} resizeMode="contain" />
      </View>
    </View>
  );
}

/** SPICE metni, uyarılar, ngspice sonucu ve malzeme listesi. "VARSAYILAN" değerler okunamamıştır, uydurulmamıştır. */
function NetlistView({ data, imageWidth, imageSize, corrections, busy, editError, onCorrect }: {
  data: NetlistResponse; imageWidth: number; imageSize: [number, number]; corrections: Correction[]; busy: boolean; editError: string;
  onCorrect: (next: Correction[]) => Promise<boolean>;
}) {
  return (
    <View>
      {data.sema_png_base64 && data.sema_boyut && (
        <CompareView schematic={data.sema_png_base64} schematicSize={data.sema_boyut} photo={data.orijinal_jpeg_base64} photoSize={imageSize}
          width={imageWidth} />
      )}
      <EditView info={data.duzenle} imageBase64={data.gorsel_jpeg_base64} width={imageWidth} corrections={corrections} busy={busy}
        error={editError} onChange={onCorrect} />
      <Text style={[styles.status, data.ngspice.durum !== 'basarili' && styles.error]}>
        {SPICE_STATUS[data.ngspice.durum] ?? data.ngspice.durum}
      </Text>
      {data.uyarilar.map((u) => <Text key={u} style={styles.error}>Uyarı: {u}</Text>)}
      <Text style={styles.subtitle}>SPICE netlist</Text>
      <View style={styles.row}>
        {Platform.OS === 'web' && <Button title="İndir (.cir)" onPress={() => downloadSpice(data.spice)} small />}
        {data.falstad_adresi && <Button title="Falstad'da aç (aynı yerleşim)" onPress={() => Linking.openURL(data.falstad_adresi!)} small />}
      </View>
      <Text style={styles.label}>
        SPICE metninde konum yazmaz: onu açan program aynı devreyi kendi düzeniyle çizer. Fotoğraftaki yerleşim için Falstad düğmesini kullanın.
      </Text>
      <Text selectable style={styles.code}>{data.spice}</Text>
      <Text style={styles.subtitle}>Malzeme listesi</Text>
      {data.malzeme.map((row) => (
        <View key={row.ad} style={styles.countRow}>
          <Text style={styles.valueName}>{row.ad} ({row.sinif})</Text>
          <Text style={[styles.count, row.deger_kaynagi === 'varsayilan' && styles.error]}>
            {row.deger_kaynagi === 'varsayilan' ? 'okunamadı' : row.deger || '—'}
          </Text>
        </View>
      ))}
      {data.atlananlar.length > 0 && (
        <Text style={styles.label}>Simülasyona girmeyen: {data.atlananlar.map((a) => a.sinif).join(', ')}</Text>
      )}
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
  code: { fontFamily: Platform.OS === 'web' ? 'monospace' : undefined, fontSize: 12, backgroundColor: '#f6f8fa', padding: 8 },
  subtitle: { fontSize: 17, fontWeight: '600', marginTop: 12, marginBottom: 4 },
  label: { color: '#555' },
  row: { flexDirection: 'row', gap: 8 },
  input: { flex: 1, borderWidth: 1, borderColor: '#ccc', borderRadius: 8, paddingHorizontal: 10, height: 44 },
  button: { flex: 1, backgroundColor: '#1f6feb', borderRadius: 8, height: 44, justifyContent: 'center' },
  buttonSmall: { flex: 0, minWidth: 72, paddingHorizontal: 16 },  // minWidth: web'de düğme ezilmesin
  buttonDisabled: { opacity: 0.5 },
  buttonText: { color: '#fff', textAlign: 'center', fontWeight: '600' },
  status: { color: '#1a7f37' },
  error: { color: '#cf222e' },
  spacer: { marginVertical: 12 },
  countRow: { flexDirection: 'row', justifyContent: 'space-between', paddingVertical: 4,
    borderBottomWidth: StyleSheet.hairlineWidth, borderColor: '#ddd' },
  count: { fontWeight: '600' },
  tab: { flex: 1, paddingVertical: 10, borderBottomWidth: 2, borderColor: '#ddd' },
  tabActive: { borderColor: '#1f6feb' },
  tabText: { textAlign: 'center', color: '#555' },
  tabTextActive: { color: '#1f6feb', fontWeight: '600' },
  valueName: { flex: 1 },
  valueRight: { alignItems: 'flex-end' },
  raw: { color: '#888', fontSize: 12 },
  netRow: { flexDirection: 'row', alignItems: 'center', gap: 8, paddingVertical: 4,
    borderBottomWidth: StyleSheet.hairlineWidth, borderColor: '#ddd' },
  netDot: { width: 14, height: 14, borderRadius: 7 },  // düğümün görseldeki rengi
});
