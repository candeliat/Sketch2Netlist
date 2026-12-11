// Fotoğraf alanlarının telefon ve web sürümlerinde ortak tip ve stilleri.
// Neden ayrı dosya: web'de "./PhotoInput" adresi PhotoInput.web.tsx'in kendisine çıkıyor; ortak kısım platformsuz bir dosyada olmalı.
import { StyleSheet } from 'react-native';

export type PhotoInputProps = {
  onPhoto: (uri: string) => void;
  onError: (message: string) => void;
  disabled?: boolean;
};

export const styles = StyleSheet.create({
  row: { flexDirection: 'row', gap: 8 },
  area: { flex: 1, minHeight: 110, borderWidth: 2, borderStyle: 'dashed', borderColor: '#1f6feb', borderRadius: 10,
    justifyContent: 'center', alignItems: 'center', padding: 12, backgroundColor: '#f3f8ff' },
  disabled: { opacity: 0.5 },
  title: { fontSize: 16, fontWeight: '600', color: '#1f6feb' },
  hint: { color: '#555', marginTop: 4, textAlign: 'center' },
});
