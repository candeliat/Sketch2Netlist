// Dört sonuç sekmesinin içerikleri: elemanlar, değerler, bağlantılar, netlist.
import { useState } from 'react';
import { Image, Linking, Platform, Pressable, StyleSheet, Text, View } from 'react-native';
import { ConnectionsResponse, Correction, DetectResponse, NetlistResponse, ValuesResponse } from './api';
import { EditView } from './EditView';
import { className } from './names';
import { codeFont, colors, GAP, WIDE_SCREEN } from './theme';
import { Button, fitImage, Heading, ImageWithList, Row } from './ui';

// Devre elemanı olmayan tespitler. Neden ayrı: sayıları çok; varsayılan görünümde elemanların önüne geçmesinler.
const HELPER_CLASSES = ['junction', 'crossover', 'terminal', 'text'];

/** Fotoğraf üstünde eleman kutuları ve sınıf başına sayılar. Listede bir türe dokununca yalnız onun kutuları görünür. */
export function ElementsView({ result, width }: { result: DetectResponse; width: number }) {
  const [chosen, setChosen] = useState<string | null>(null);
  const visible = result.tespitler.filter((d) => (chosen ? d.sinif === chosen : !HELPER_CLASSES.includes(d.sinif)));
  const boxes = (scale: number) => visible.map((d, i) => (
    <View key={i} style={[styles.box, { left: d.kutu[0] * scale, top: d.kutu[1] * scale, width: (d.kutu[2] - d.kutu[0]) * scale,
      height: (d.kutu[3] - d.kutu[1]) * scale }]} />
  ));
  return (
    <ImageWithList image={result.gorsel_jpeg_base64} size={result.boyut} width={width} overlay={boxes}>
      <Heading>Bulunan elemanlar</Heading>
      <Text style={styles.listHint}>Çizimde görmek için bir türe dokunun.</Text>
      {Object.entries(result.sinif_sayilari).map(([name, count]) => (
        <Pressable key={name} onPress={() => setChosen(chosen === name ? null : name)} accessibilityRole="button"
          accessibilityState={{ selected: chosen === name }} style={chosen === name && styles.chosen}>
          <Row name={className(name)} value={count} />
        </Pressable>
      ))}
      {result.toplam === 0 && <Text style={styles.text}>Eleman bulunamadı. Devreyi daha yakından ve düz çekip yeniden deneyin.</Text>}
    </ImageWithList>
  );
}

/** Okunan ad ve değerler; altında OCR'ın ham okuması (düzeltme kuralları yanılabilir). */
export function ValuesView({ values, width }: { values: ValuesResponse; width: number }) {
  return (
    <ImageWithList image={values.gorsel_jpeg_base64} size={values.boyut} width={width}>
      <Heading>Elemanlar ve değerleri</Heading>
      {values.elemanlar.map((row) => (
        <Row key={row.no} name={`${row.no}. ${row.ad ?? className(row.sinif)}`} value={row.deger ?? 'değer yok'} missing={!row.deger}
          note={`Okunan: ${row.yazilar.map((t) => t.metin).join(', ')}`} />
      ))}
      {values.bos_eleman > 0 && <Text style={styles.text}>Yazısı bulunamayan eleman: {values.bos_eleman}</Text>}
      {values.baglanmayan.length > 0 && <Text style={styles.text}>Bağlanmayan yazılar: {values.baglanmayan.join(', ')}</Text>}
    </ImageWithList>
  );
}

/** Renkli düğüm görseli ve düğüm listesi: her düğümde birbirine telle bağlı elemanların numaraları (görseldeki kırmızı numaralar). */
export function ConnectionsView({ data, width }: { data: ConnectionsResponse; width: number }) {
  const name = (no: number) => `${no}. ${className(data.elemanlar.find((e) => e.no === no)?.sinif ?? '?')}`;
  return (
    <ImageWithList image={data.gorsel_jpeg_base64} size={data.boyut} width={width}>
      <Heading>Birbirine bağlı elemanlar</Heading>
      {data.dugumler.map((net) => (
        <View key={net.no} style={styles.net}>
          <View style={[styles.netColor, { backgroundColor: net.renk }]} />
          <Text style={styles.netText}>{net.elemanlar.map(name).join(', ')}</Text>
        </View>
      ))}
      {data.dugumler.length === 0 && <Text style={styles.text}>Birden çok elemanı birleştiren tel bulunamadı.</Text>}
      {data.baglanmayan_uc > 0 && (
        <Text style={styles.text}>Hiçbir tele bağlanmayan uç (görselde kırmızı nokta): {data.baglanmayan_uc}</Text>
      )}
    </ImageWithList>
  );
}

// ngspice sonucunun kullanıcıya gösterilen adı.
const SPICE_STATUS: Record<string, string> = {
  basarili: 'ngspice devreyi çözdü.', hatali: 'ngspice hata verdi.', zaman_asimi: 'ngspice zaman aşımına uğradı.',
  kurulu_degil: 'ngspice sunucuda kurulu değil, simülasyon denetimi yapılmadı.',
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
  const column = width >= WIDE_SCREEN ? (width - GAP) / 2 : width;
  return (
    <View style={width >= WIDE_SCREEN ? styles.columns : styles.stacked}>
      <View style={{ width: column }}>
        <Heading>Çizim</Heading>
        <Image source={{ uri: `data:image/jpeg;base64,${photo}` }} style={fitImage(photoSize, column)} />
      </View>
      <View style={{ width: column }}>
        <Heading>Temiz şema</Heading>
        <Image source={{ uri: `data:image/png;base64,${schematic}` }} style={fitImage(schematicSize, column)} />
      </View>
    </View>
  );
}

/** Uyarılar tek kutuda. Neden: alt alta kırmızı satırlar hata gibi okunuyordu; bunlar denetlenecek noktalar. */
function Warnings({ data }: { data: NetlistResponse }) {
  const skipped = data.atlananlar.map((a) => className(a.sinif)).join(', ');
  if (data.uyarilar.length === 0 && !skipped) return null;
  return (
    <View style={styles.warnings}>
      <Heading>Denetlenecek noktalar</Heading>
      {data.uyarilar.map((u) => <Text key={u} style={styles.warning}>{u}</Text>)}
      {skipped !== '' && <Text style={styles.warning}>Simülasyona girmeyen: {skipped}</Text>}
    </View>
  );
}

/** SPICE metni ve dışa aktarma düğmeleri. */
function SpiceText({ data, fill }: { data: NetlistResponse; fill: boolean }) {
  return (
    <View style={fill && styles.column}>
      <Heading>SPICE netlist</Heading>
      <View style={styles.buttons}>
        {Platform.OS === 'web' && <Button title="Netlisti indir (.cir)" onPress={() => downloadSpice(data.spice)} />}
        {data.falstad_adresi && <Button title="Falstad'da aç" kind="plain" onPress={() => Linking.openURL(data.falstad_adresi!)} />}
      </View>
      <Text selectable style={styles.code}>{data.spice}</Text>
      <Text style={styles.text}>{SPICE_STATUS[data.ngspice.durum] ?? data.ngspice.durum}</Text>
      <Text style={styles.text}>
        SPICE metninde konum yazmaz; onu açan program devreyi kendi düzeniyle çizer. Çizimdeki yerleşimi görmek için Falstad'da açın.
      </Text>
    </View>
  );
}

/** Netlist sekmesi: karşılaştırma, uyarılar, elle düzeltme, SPICE metni ve malzeme listesi. Okunamayan değer uydurulmaz. */
export function NetlistView({ data, width, imageSize, corrections, busy, editError, onCorrect }: {
  data: NetlistResponse; width: number; imageSize: [number, number]; corrections: Correction[]; busy: boolean; editError: string;
  onCorrect: (next: Correction[]) => Promise<boolean>;
}) {
  const wide = width >= WIDE_SCREEN;
  return (
    <View style={styles.sections}>
      {data.sema_png_base64 && data.sema_boyut && (
        <CompareView schematic={data.sema_png_base64} schematicSize={data.sema_boyut} photo={data.orijinal_jpeg_base64} photoSize={imageSize}
          width={width} />
      )}
      <Warnings data={data} />
      <EditView info={data.duzenle} imageBase64={data.gorsel_jpeg_base64} width={width} corrections={corrections} busy={busy}
        error={editError} onChange={onCorrect} />
      <View style={wide ? styles.columns : styles.sections}>
        <SpiceText data={data} fill={wide} />
        <View style={wide && styles.column}>
          <Heading>Malzeme listesi</Heading>
          {data.malzeme.map((row) => {
            const missing = row.deger_kaynagi === 'varsayilan';
            return (
              <Row key={row.ad} name={`${row.ad} (${className(row.sinif)})`} value={missing ? 'okunamadı' : row.deger}
                missing={missing} />
            );
          })}
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  text: { color: colors.muted, fontSize: 14, lineHeight: 20, marginTop: 8, maxWidth: 620 },
  listHint: { color: colors.muted, fontSize: 14, marginBottom: 4 },
  chosen: { backgroundColor: colors.penSoft },
  box: { position: 'absolute', borderWidth: 2, borderColor: colors.pen, boxShadow: '0 0 0 1px #ffffff' },  // beyaz kenar: koyu ve mavi kâğıtta da seçilsin
  net: { flexDirection: 'row', gap: 12, paddingVertical: 8, borderBottomWidth: 1, borderColor: colors.line },
  netColor: { width: 24, height: 5, borderRadius: 2, marginTop: 8 },  // düğümün görseldeki rengi; neden çizgi: tel gibi okunsun
  netText: { flex: 1, color: colors.text, fontSize: 15, lineHeight: 21 },
  columns: { flexDirection: 'row', gap: GAP, alignItems: 'flex-start' },
  column: { flex: 1 },
  stacked: { gap: 16 },
  sections: { gap: 32 },
  buttons: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginBottom: 12 },
  code: { fontFamily: codeFont, fontSize: 13, lineHeight: 20, color: colors.text, backgroundColor: colors.paper, padding: 12, borderRadius: 6 },
  warnings: { backgroundColor: colors.warningSoft, borderRadius: 6, padding: 16, gap: 4 },
  warning: { color: colors.warning, fontSize: 14, lineHeight: 20, maxWidth: 820 },
});
