// Fotoğraf alanlarının telefon ve web sürümlerinde ortak tip ve stilleri.
// Neden ayrı dosya: web'de "./PhotoInput" adresi PhotoInput.web.tsx'in kendisine çıkıyor; ortak kısım platformsuz bir dosyada olmalı.
import { StyleSheet } from 'react-native';
import { colors, headingFont } from './theme';

export type PhotoInputProps = {
  onPhoto: (uri: string) => void;
  onError: (message: string) => void;
  disabled?: boolean;
  compact?: boolean;  // sonuç varken alan küçülür; neden: sonuçlar ekranın altına itilmesin
};

export const styles = StyleSheet.create({
  row: { flexDirection: 'row', flexWrap: 'wrap', gap: 12 },
  area: { flex: 1, minWidth: 150, minHeight: 120, borderWidth: 1, borderColor: colors.grid, borderRadius: 6, justifyContent: 'center',
    alignItems: 'center', padding: 12, backgroundColor: colors.paper },
  compact: { minHeight: 64 },
  disabled: { opacity: 0.5 },
  title: { fontFamily: headingFont, fontSize: 18, fontWeight: '600', color: colors.pen, textAlign: 'center' },
  hint: { color: colors.muted, fontSize: 14, marginTop: 4, textAlign: 'center' },
});
