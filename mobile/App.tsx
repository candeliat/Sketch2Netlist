// Ana ekran: fotoğraf çek/seç → dizüstündeki sunucuya gönder → bulunan elemanları göster.
// Sekmeler: Elemanlar (Aşama 4, tespit), Değerler (Aşama 5, OCR), Bağlantılar (Aşama 6, teller) ve Netlist (Aşama 7, SPICE).
import { useEffect, useState } from 'react';
import { ActivityIndicator, Platform, Pressable, ScrollView, StyleSheet, Text, TextInput, useWindowDimensions, View } from 'react-native';
import { StatusBar } from 'expo-status-bar';
import { PhotoInput } from './src/PhotoInput';
import {
  checkHealth, ConnectionsResponse, Correction, correctNetlist, detectImage, DetectResponse, NetlistResponse, readConnections, readNetlist, readValues,
  ValuesResponse,
} from './src/api';
import { ConnectionsView, ElementsView, NetlistView, ValuesView } from './src/Results';
import { loadServerUrl, saveServerUrl } from './src/settings';
import { colors, headingFont, MAX_CONTENT_WIDTH, PADDING } from './src/theme';
import { Button } from './src/ui';

type Status = { kind: 'idle' | 'ok' | 'error'; text: string };
type Tab = 'elemanlar' | 'degerler' | 'baglantilar' | 'netlist';
const TABS: { key: Tab; title: string }[] = [
  { key: 'elemanlar', title: 'Elemanlar' }, { key: 'degerler', title: 'Değerler' }, { key: 'baglantilar', title: 'Bağlantılar' },
  { key: 'netlist', title: 'Netlist' },
];

export default function App() {
  const [serverUrl, setServerUrl] = useState('');
  const [server, setServer] = useState<Status>({ kind: 'idle', text: 'Sunucu aranıyor' });
  const [serverOpen, setServerOpen] = useState(false);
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
  // İçeriğin ölçülen genişliği. Neden: web'de pencere genişliğine kaydırma çubuğu da dahil, görsel o kadar taşıyordu.
  const [measured, setMeasured] = useState<number | null>(null);

  // Açılışta sunucu denenir. Neden: adres yanlışsa bu, fotoğraf gönderilmeden önce anlaşılsın.
  useEffect(() => { loadServerUrl().then(connect); }, []);

  async function connect(address: string) {
    const url = saveServerUrl(address);
    setServerUrl(url);
    setServer({ kind: 'idle', text: 'Sunucu aranıyor' });
    try {
      const h = await checkHealth(url);
      setServer(h.model_var ? { kind: 'ok', text: 'Sunucu bağlı' } : { kind: 'error', text: 'Sunucuda model dosyası (best.pt) yok' });
      setServerOpen(!h.model_var);
    } catch {
      setServer({ kind: 'error', text: 'Sunucuya ulaşılamadı' });
      setServerOpen(true);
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
      setStatus({ kind: 'ok', text: `${r.toplam} eleman bulundu (${seconds(r.sure_ms)}).` });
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
      setStatus({ kind: 'ok', text: `${v.yazi_sayisi} yazı okundu, ${v.elemanlar.length} elemana bağlandı (${seconds(v.sure_ms)}).` });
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
      setStatus({ kind: 'ok', text: `${c.dugumler.length} bağlantı düğümü bulundu (${seconds(c.sure_ms)}).` });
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
      setStatus({ kind: 'ok', text: `${n.elemanlar.length} elemanlı netlist hazır (${seconds(n.sure_ms)}).` });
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

  const contentWidth = measured ?? Math.min(width, MAX_CONTENT_WIDTH) - 2 * PADDING;
  return (
    <View style={styles.screen}>
      <StatusBar style="dark" />
      <ScrollView contentContainerStyle={styles.content}>
        <View style={styles.header} onLayout={(e) => setMeasured(e.nativeEvent.layout.width)}>
          <View style={styles.headerText}>
            <Text accessibilityRole="header" style={styles.title}>Sketch2Netlist</Text>
            <Text style={styles.intro}>Elle çizilmiş devrenin fotoğrafından temiz şema ve SPICE netlisti çıkarır.</Text>
          </View>
          <Pressable onPress={() => setServerOpen(!serverOpen)} accessibilityRole="button" accessibilityState={{ expanded: serverOpen }}
            style={styles.server}>
            <View style={[styles.serverDot, { backgroundColor: TONES[server.kind] }]} />
            <Text style={[styles.serverText, { color: TONES[server.kind] }]}>{server.text}</Text>
          </Pressable>
        </View>
        {serverOpen && (
          <View style={styles.serverForm}>
            <Text style={styles.hint}>Sunucu adresi (telefondan bağlanırken bilgisayar aynı Wi-Fi'da olmalı)</Text>
            <View style={styles.row}>
              <TextInput style={styles.input} value={serverUrl} onChangeText={setServerUrl} accessibilityLabel="Sunucu adresi"
                autoCapitalize="none" autoCorrect={false} keyboardType="url" onSubmitEditing={() => connect(serverUrl)} />
              <Button title="Bağlan" onPress={() => connect(serverUrl)} />
            </View>
          </View>
        )}

        <PhotoInput onPhoto={send} onError={(text) => setStatus({ kind: 'error', text })} disabled={busy} compact={photoUri !== null} />

        {status.text !== '' && (
          <View style={styles.status} accessibilityLiveRegion="polite">
            {busy && <ActivityIndicator color={colors.pen} />}
            <Text style={[styles.statusText, { color: TONES[status.kind] }]}>{status.text}</Text>
          </View>
        )}

        {result && (
          <View style={styles.tabs} accessibilityRole="tablist">
            {TABS.map((t) => (
              <Pressable key={t.key} onPress={() => setTab(t.key)} accessibilityRole="tab" accessibilityState={{ selected: tab === t.key }}
                style={[styles.tab, tab === t.key && styles.tabActive]}>
                <Text numberOfLines={1} style={[styles.tabText, tab === t.key && styles.tabTextActive]}>{t.title}</Text>
              </Pressable>
            ))}
          </View>
        )}
        {result && tab === 'elemanlar' && <ElementsView result={result} width={contentWidth} />}
        {result && tab === 'degerler' && (values
          ? <ValuesView values={values} width={contentWidth} />
          : <Start text="Çizimdeki yazıları okur ve her değeri kendi elemanına bağlar. Birkaç dakika sürebilir."
              title="Değerleri oku" onPress={loadValues} disabled={busy} />)}
        {result && tab === 'baglantilar' && (connections
          ? <ConnectionsView data={connections} width={contentWidth} />
          : <Start text="Telleri izler, hangi elemanların birbirine bağlı olduğunu bulur. Yarım dakika kadar sürebilir."
              title="Bağlantıları çıkar" onPress={loadConnections} disabled={busy} />)}
        {result && tab === 'netlist' && (netlist
          ? <NetlistView data={netlist} width={contentWidth} imageSize={result.boyut} corrections={corrections} busy={busy}
              editError={editError} onCorrect={correct} />
          : <Start text="Elemanları, değerleri ve telleri birleştirip temiz şemayı ve SPICE netlistini çıkarır. Bir dakika kadar sürebilir."
              title="Netlist çıkar" onPress={loadNetlist} disabled={busy} />)}
      </ScrollView>
    </View>
  );
}

/** Süreyi saniye olarak yazar: 12345 → "12,3 sn". */
function seconds(ms: number) {
  return `${(ms / 1000).toFixed(1).replace('.', ',')} sn`;
}

/** Henüz çalıştırılmamış sekme: ne yapacağını anlatır ve başlatır. */
function Start({ text, title, onPress, disabled }: { text: string; title: string; onPress: () => void; disabled: boolean }) {
  return (
    <View style={styles.start}>
      <Text style={styles.startText}>{text}</Text>
      <Button title={title} onPress={onPress} disabled={disabled} />
    </View>
  );
}

const TONES: Record<Status['kind'], string> = { idle: colors.muted, ok: colors.ok, error: colors.error };

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.page },
  content: { width: '100%', maxWidth: MAX_CONTENT_WIDTH, alignSelf: 'center', padding: PADDING, gap: 16, paddingBottom: 64,
    paddingTop: Platform.OS === 'web' ? 24 : 48 },  // telefonda durum çubuğunun altında kalmasın
  header: { flexDirection: 'row', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'flex-start', gap: 8 },
  headerText: { flexShrink: 1 },
  title: { color: colors.text, fontFamily: headingFont, fontSize: 30, fontWeight: '700' },
  intro: { color: colors.muted, fontSize: 16, lineHeight: 22, marginTop: 2 },
  server: { flexDirection: 'row', alignItems: 'center', gap: 8, minHeight: 44 },
  serverDot: { width: 10, height: 10, borderRadius: 5 },
  serverText: { fontSize: 15, textDecorationLine: 'underline' },
  serverForm: { gap: 8, maxWidth: 560 },
  hint: { color: colors.muted, fontSize: 14 },
  row: { flexDirection: 'row', gap: 8 },
  input: { flex: 1, minWidth: 0, borderWidth: 1, borderColor: colors.muted, borderRadius: 6, paddingHorizontal: 12, height: 44, fontSize: 16,
    color: colors.text },
  status: { flexDirection: 'row', alignItems: 'center', gap: 12 },
  statusText: { flexShrink: 1, fontSize: 15, lineHeight: 21 },
  tabs: { flexDirection: 'row', borderBottomWidth: 1, borderColor: colors.line },
  tab: { flexGrow: 1, flexBasis: 'auto', maxWidth: 180, minHeight: 44, justifyContent: 'center', paddingHorizontal: 4, borderBottomWidth: 3,
    borderColor: 'transparent' },
  tabActive: { borderColor: colors.pen },
  tabText: { textAlign: 'center', color: colors.muted, fontFamily: headingFont, fontSize: 16 },
  tabTextActive: { color: colors.pen, fontWeight: '600' },
  start: { alignItems: 'flex-start', gap: 16, paddingVertical: 16 },
  startText: { color: colors.text, fontSize: 16, lineHeight: 24, maxWidth: 560 },
});
