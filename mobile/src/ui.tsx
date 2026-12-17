// Ekranların ortak parçaları: düğme, bölüm başlığı, liste satırı, görsel + liste düzeni.
import { ReactNode } from 'react';
import { Image, Pressable, StyleSheet, Text, View } from 'react-native';
import { colors, GAP, headingFont, MAX_IMAGE_HEIGHT, WIDE_SCREEN } from './theme';

// Yan yana düzende görselin aldığı en büyük pay; kalanı listenin.
const IMAGE_SHARE = 0.62;
// Yan listenin en büyük genişliği (px). Neden: ad solda, değer sağda; araları açılınca satır takip edilemiyor.
const SIDE_MAX_WIDTH = 480;

type ButtonProps = { title: string; onPress: () => void; disabled?: boolean; active?: boolean; kind?: 'main' | 'plain' };

/** Düğme. "main": ekranın asıl işi (dolu), "plain": yardımcı iş (çerçeveli); active: seçili seçenek. */
export function Button({ title, onPress, disabled, active, kind = 'main' }: ButtonProps) {
  const filled = kind === 'main' || active;
  return (
    <Pressable onPress={onPress} disabled={disabled} accessibilityRole="button" accessibilityState={{ disabled, selected: active }}
      style={({ pressed }) => [styles.button, filled && styles.filled, pressed && styles.pressed, disabled && !active && styles.disabled]}>
      <Text style={[styles.buttonText, filled && styles.filledText]}>{title}</Text>
    </Pressable>
  );
}

export function Heading({ children }: { children: ReactNode }) {
  return <Text accessibilityRole="header" style={styles.heading}>{children}</Text>;
}

/** Liste satırı: solda ad, sağda değer; note değerin altında küçük yazılır. */
export function Row({ name, value, note, missing }: { name: string; value: string | number; note?: string; missing?: boolean }) {
  return (
    <View style={styles.row}>
      <Text style={styles.rowName}>{name}</Text>
      <View style={styles.rowRight}>
        <Text style={[styles.rowValue, missing && styles.missing]}>{value}</Text>
        {note !== undefined && <Text style={styles.note}>{note}</Text>}
      </View>
    </View>
  );
}

/** Görselin oranını bozmadan verilen genişliğe ve MAX_IMAGE_HEIGHT'a sığan ölçüsü. */
export function fitImage([w, h]: [number, number], width: number) {
  const scale = Math.min(width / w, MAX_IMAGE_HEIGHT / h);
  return { width: w * scale, height: h * scale };
}

/** Sonuç görseli ve yanında (dar ekranda altında) liste. overlay: görselin üstüne çizilenler, verilen ölçekle. */
export function ImageWithList({ image, size, width, children, overlay }: {
  image: string; size: [number, number]; width: number; children: ReactNode; overlay?: (scale: number) => ReactNode;
}) {
  const wide = width >= WIDE_SCREEN;
  const shown = fitImage(size, wide ? width * IMAGE_SHARE : width);
  return (
    <View style={wide ? styles.beside : styles.stacked}>
      <View style={shown}>
        <Image source={{ uri: `data:image/jpeg;base64,${image}` }} style={shown} />
        {overlay?.(shown.width / size[0])}
      </View>
      <View style={wide ? styles.side : undefined}>{children}</View>
    </View>
  );
}

const styles = StyleSheet.create({
  button: { minHeight: 44, paddingHorizontal: 16, justifyContent: 'center', borderRadius: 6, borderWidth: 1, borderColor: colors.pen,
    backgroundColor: colors.page },
  filled: { backgroundColor: colors.pen },
  pressed: { opacity: 0.75 },
  disabled: { opacity: 0.45 },
  buttonText: { color: colors.pen, fontFamily: headingFont, fontSize: 16, fontWeight: '600', textAlign: 'center' },
  filledText: { color: '#ffffff' },
  heading: { color: colors.text, fontFamily: headingFont, fontSize: 20, fontWeight: '600', marginBottom: 8 },
  row: { flexDirection: 'row', justifyContent: 'space-between', gap: 16, paddingVertical: 8, borderBottomWidth: 1, borderColor: colors.line },
  rowName: { flex: 1, color: colors.text, fontSize: 15 },
  rowRight: { alignItems: 'flex-end', flexShrink: 1 },
  rowValue: { color: colors.text, fontSize: 15, fontWeight: '600' },
  missing: { color: colors.warning },
  note: { color: colors.muted, fontSize: 13, textAlign: 'right' },
  beside: { flexDirection: 'row', gap: GAP, alignItems: 'flex-start' },
  stacked: { gap: 16 },
  side: { flex: 1, maxWidth: SIDE_MAX_WIDTH },
});
