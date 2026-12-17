// Elle düzeltme ekranı: kutuya dokun → tür/değer düzelt; iki uca dokun → bağla; tek uca dokun → ayır.
// Neden düzeltme listesi: sunucu listeyi her seferinde özgün sonuca baştan uygular; "geri al" yalnız son kaydı siler.
import { useState } from 'react';
import { Image, Pressable, StyleSheet, Text, TextInput, useWindowDimensions, View } from 'react-native';
import { Correction, EditElement, EditInfo, EditPin } from './api';

// Uç noktasının görünen çapı ve dokunma alanı (px). Neden ayrı: nokta çizimi örtmesin ama parmakla tutulabilsin.
const DOT = 12;
const TOUCH = 22;
// Görsel ile panel pencereye birlikte sığsın diye görsel yüksekliği = pencere - bu pay (px), ama en az MIN_HEIGHT.
// Neden: dikey fotoğraf geniş ekranda birkaç ekran boyu oluyor, iki ucu ve düğmeleri birden görmek zorlaşıyordu.
const HEIGHT_MARGIN = 80;
const MIN_HEIGHT = 480;
// Görselin yanında en az bu kadar yer (px) varsa panel yana gelir. Neden: altta kalınca her düzeltmede kaydırmak gerekiyordu.
const PANEL_MIN_WIDTH = 360;
const GAP = 16;
// Değeri olan sınıflar; diyot ve transistörde değer netliste girmez.
const VALUE_CLASSES = ['resistor', 'capacitor.unpolarized', 'capacitor.polarized', 'inductor', 'voltage.dc', 'voltage.battery', 'voltage.ac',
  'current.dc', 'current.ac'];
const CLASS_NAMES: Record<string, string> = {
  resistor: 'Direnç', 'capacitor.unpolarized': 'Kondansatör', 'capacitor.polarized': 'Kutuplu kondansatör', inductor: 'Bobin',
  diode: 'Diyot', 'diode.light_emitting': 'LED', 'transistor.bjt': 'Transistör (BJT)', 'transistor.fet': 'Transistör (FET)',
  'voltage.dc': 'DC kaynak', 'voltage.battery': 'Pil', 'voltage.ac': 'AC kaynak', 'current.dc': 'DC akım kaynağı', 'current.ac': 'AC akım kaynağı', operational_amplifier: 'Op-amp', gnd: 'Toprak',
  terminal: 'Açık uç', switch: 'Anahtar', lamp: 'Lamba', integrated_circuit: 'Entegre', logic_gate: 'Mantık kapısı',
};
const FLIP_NAMES: Record<string, string> = {
  diode: 'Yönünü çevir', 'diode.light_emitting': 'Yönünü çevir', 'transistor.bjt': 'Kollektör ↔ emetör', 'transistor.fet': 'Savak ↔ kaynak',
  operational_amplifier: 'Girişleri çevir (+ ↔ −)',
};
const className = (name: string) => CLASS_NAMES[name] ?? name;
const label = (e?: EditElement) => (e ? [e.ad, className(e.sinif)].filter(Boolean).join(' · ') : '?');

type Props = {
  info: EditInfo; imageBase64: string; width: number; corrections: Correction[]; busy: boolean; error: string;
  onChange: (next: Correction[]) => Promise<boolean>;
};

export function EditView({ info, imageBase64, width, corrections, busy, error, onChange }: Props) {
  const [element, setElement] = useState<number | null>(null);
  const [pins, setPins] = useState<EditPin[]>([]);
  const { height: windowHeight } = useWindowDimensions();
  const scale = Math.min(width / info.boyut[0], Math.max(windowHeight - HEIGHT_MARGIN, MIN_HEIGHT) / info.boyut[1]);
  const imageWidth = info.boyut[0] * scale;
  const panelWidth = width - imageWidth - GAP;
  const beside = panelWidth >= PANEL_MIN_WIDTH;
  const find = (no: number) => info.elemanlar.find((e) => e.no === no);
  const selected = element === null ? undefined : find(element);

  function clear() {
    setElement(null);
    setPins([]);
  }

  // Seçim yalnız düzeltme kabul edilince temizlenir: hatalı değerde kullanıcı yazdığını kaybetmesin.
  async function apply(next: Correction[]) {
    if (await onChange(next)) clear();
  }

  function tapPin(pin: EditPin) {
    setElement(null);
    const same = (p: EditPin) => p.eleman === pin.eleman && p.x === pin.x && p.y === pin.y;
    setPins(pins.some(same) ? pins.filter((p) => !same(p)) : [...pins.slice(-1), pin]);
  }

  // Tür değişince o elemana elle girilmiş değer düşer: eski birim yeni türe uymaz.
  function changeClass(no: number, sinif: string) {
    const kept = corrections.filter((c) => !(c.tur === 'deger' && c.eleman === no) && !(c.tur === 'sinif' && c.eleman === no));
    apply([...kept, { tur: 'sinif', eleman: no, sinif }]);
  }

  function changeValue(no: number, deger: string) {
    apply([...corrections.filter((c) => !(c.tur === 'deger' && c.eleman === no)), { tur: 'deger', eleman: no, deger }]);
  }

  const point = ({ eleman, x, y }: EditPin) => ({ eleman, x, y });
  const connected = pins.length === 2 && pins[0].dugum !== null && pins[0].dugum === pins[1].dugum;
  return (
    <View>
      <Text style={styles.title}>Düzelt</Text>
      <Text style={styles.hint}>
        Türü, değeri ya da kutbu yanlışsa elemanın kutusuna dokunun. Bağlantı için uç noktalarına dokunun: aynı renkteki uçlar bağlıdır, kırmızı uç boştadır.
      </Text>
      <View style={beside && styles.beside}>
      <View style={{ width: imageWidth, height: info.boyut[1] * scale }}>
        <Image source={{ uri: `data:image/jpeg;base64,${imageBase64}` }} style={StyleSheet.absoluteFill} resizeMode="stretch" />
        {info.elemanlar.map((e) => (
          <Pressable key={`e${e.no}`} disabled={busy} accessibilityRole="button" accessibilityLabel={`Eleman ${label(e)}`}
            onPress={() => { setPins([]); setElement(e.no); }}
            style={[styles.box, element === e.no && styles.boxSelected, { left: e.kutu[0] * scale, top: e.kutu[1] * scale,
              width: (e.kutu[2] - e.kutu[0]) * scale, height: (e.kutu[3] - e.kutu[1]) * scale }]} />
        ))}
        {info.uclar.map((p, i) => {
          const active = pins.some((q) => q.eleman === p.eleman && q.x === p.x && q.y === p.y);
          return (
            <Pressable key={`u${i}`} disabled={busy} accessibilityRole="button" accessibilityLabel={`Uç ${label(find(p.eleman))}`}
              onPress={() => tapPin(p)} style={[styles.touch, { left: p.x * scale - TOUCH / 2, top: p.y * scale - TOUCH / 2 }]}>
              <View style={[styles.dot, { backgroundColor: p.renk ?? '#ff0000' }, active && styles.dotSelected]} />
            </Pressable>
          );
        })}
      </View>

      <View style={beside && { width: panelWidth }}>
      {selected && (
        <ElementPanel key={`${selected.no}-${selected.sinif}`} element={selected} classes={info.siniflar} busy={busy}
          onFlip={() => apply([...corrections, { tur: 'cevir', eleman: selected.no }])}
          onClass={(name) => changeClass(selected.no, name)} onValue={(text) => changeValue(selected.no, text)} />
      )}
      {pins.length > 0 && (
        <View style={styles.panel}>
          <Text style={styles.panelTitle}>Seçilen: {pins.map((p) => label(find(p.eleman))).join('  —  ')}</Text>
          {pins.length === 1 && <Text style={styles.hint}>Bağlamak için ikinci uca dokunun ya da bu ucu ayırın.</Text>}
          {connected && <Text style={styles.hint}>Bu iki uç zaten bağlı.</Text>}
          <View style={styles.row}>
            {pins.length === 2 && !connected && (
              <Action title="Bağla" disabled={busy} onPress={() => apply([...corrections, { tur: 'bagla', a: point(pins[0]), b: point(pins[1]) }])} />
            )}
            {pins.length === 1 && pins[0].dugum !== null && (
              <Action title="Bu ucu ayır" disabled={busy} onPress={() => apply([...corrections, { tur: 'ayir', a: point(pins[0]) }])} />
            )}
            {pins.length === 1 && (  // küçük elemanda uçların dokunma alanı kutuyu kapatıyor; türe buradan da ulaşılsın
              <Action title={`${find(pins[0].eleman)?.ad ?? 'Eleman'}: tür ve değer`} disabled={busy}
                onPress={() => { setElement(pins[0].eleman); setPins([]); }} />
            )}
            <Action title="Vazgeç" disabled={busy} onPress={clear} />
          </View>
        </View>
      )}
      {error !== '' && <Text style={styles.error}>{error}</Text>}
      {corrections.length > 0 && (
        <View style={styles.row}>
          <Text style={styles.hint}>{corrections.length} düzeltme uygulandı.</Text>
          <Action title="Sonuncuyu geri al" disabled={busy} onPress={() => apply(corrections.slice(0, -1))} />
          <Action title="Hepsini sil" disabled={busy} onPress={() => apply([])} />
        </View>
      )}
      </View>
      </View>
    </View>
  );
}

/** Seçilen elemanın tür düğmeleri ve değer kutusu. */
function ElementPanel({ element, classes, busy, onClass, onValue, onFlip }: {
  element: EditElement; classes: string[]; busy: boolean; onClass: (name: string) => void; onValue: (text: string) => void;
  onFlip: () => void;
}) {
  const read = element.deger_kaynagi === 'ocr' || element.deger_kaynagi === 'elle';
  // AC kaynağın netlist değeri "SIN(0 5 1k)" biçiminde; kutuya olduğu gibi konsa geri okunamaz.
  const [text, setText] = useState(read && !element.sinif.endsWith('.ac') ? element.deger ?? '' : '');
  return (
    <View style={styles.panel}>
      <Text style={styles.panelTitle}>{label(element)}</Text>
      {VALUE_CLASSES.includes(element.sinif) && (
        <View style={styles.row}>
          <TextInput style={styles.input} value={text} onChangeText={setText} placeholder="Değer (4.7k, 100nF, 12V, 2mA)" placeholderTextColor="#888" autoCapitalize="none"
            autoCorrect={false} onSubmitEditing={() => text.trim() && onValue(text.trim())} />
          <Action title="Değeri kaydet" disabled={busy || !text.trim()} onPress={() => onValue(text.trim())} />
        </View>
      )}
      {element.cevrilebilir && (
        <View style={styles.row}><Action title={FLIP_NAMES[element.sinif] ?? 'Kutbu çevir (+ ↔ −)'} disabled={busy} onPress={onFlip} /></View>
      )}
      <Text style={styles.hint}>Tür:</Text>
      <View style={styles.row}>
        {classes.map((name) => (
          <Action key={name} title={className(name)} active={name === element.sinif} disabled={busy || name === element.sinif}
            onPress={() => onClass(name)} />
        ))}
      </View>
    </View>
  );
}

function Action({ title, onPress, disabled, active }: { title: string; onPress: () => void; disabled?: boolean; active?: boolean }) {
  return (
    <Pressable onPress={onPress} disabled={disabled} accessibilityRole="button"
      style={[styles.action, active && styles.actionActive, disabled && !active && styles.disabled]}>
      <Text style={[styles.actionText, active && styles.actionTextActive]}>{title}</Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  title: { fontSize: 17, fontWeight: '600', marginTop: 12, marginBottom: 4 },
  hint: { color: '#555', marginBottom: 4 },
  beside: { flexDirection: 'row', gap: GAP },
  box: { position: 'absolute', borderWidth: 1, borderColor: '#1f6feb88' },
  boxSelected: { borderWidth: 3, borderColor: '#1f6feb', backgroundColor: '#1f6feb22' },
  touch: { position: 'absolute', width: TOUCH, height: TOUCH, alignItems: 'center', justifyContent: 'center' },
  dot: { width: DOT, height: DOT, borderRadius: DOT / 2, borderWidth: 1, borderColor: '#fff' },
  dotSelected: { width: DOT * 1.7, height: DOT * 1.7, borderRadius: DOT, borderWidth: 3, borderColor: '#000' },
  panel: { marginTop: 8, padding: 12, gap: 8, borderRadius: 8, backgroundColor: '#f3f8ff' },
  panelTitle: { fontWeight: '600' },
  row: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, alignItems: 'center', marginTop: 4 },
  input: { flexGrow: 1, minWidth: 180, height: 40, borderWidth: 1, borderColor: '#ccc', borderRadius: 8, paddingHorizontal: 10,
    backgroundColor: '#fff' },
  action: { paddingHorizontal: 12, height: 40, justifyContent: 'center', borderRadius: 8, borderWidth: 1, borderColor: '#1f6feb',
    backgroundColor: '#fff' },
  actionActive: { backgroundColor: '#1f6feb' },
  actionText: { color: '#1f6feb', fontWeight: '600' },
  actionTextActive: { color: '#fff' },
  disabled: { opacity: 0.5 },
  error: { color: '#cf222e', marginTop: 8 },
});
