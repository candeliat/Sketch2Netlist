// Sınıf adlarının Türkçe karşılıkları (modelin sınıf adları İngilizce).
const CLASS_NAMES: Record<string, string> = {
  resistor: 'Direnç', 'capacitor.unpolarized': 'Kondansatör', 'capacitor.polarized': 'Kutuplu kondansatör', inductor: 'Bobin',
  diode: 'Diyot', 'diode.light_emitting': 'LED', 'transistor.bjt': 'BJT transistör', 'transistor.fet': 'FET transistör',
  'voltage.dc': 'DC kaynak', 'voltage.battery': 'Pil', 'voltage.ac': 'AC kaynak', 'current.dc': 'DC akım kaynağı',
  'current.ac': 'AC akım kaynağı', operational_amplifier: 'Op-amp', gnd: 'Toprak', terminal: 'Açık uç', switch: 'Anahtar',
  lamp: 'Lamba', integrated_circuit: 'Entegre', logic_gate: 'Mantık kapısı', junction: 'Birleşim noktası',
  crossover: 'Tel atlaması', text: 'Yazı', other_component: 'Diğer eleman',
};

/** Sınıfın Türkçe adı; listede yoksa modelin verdiği ad. */
export const className = (name: string) => CLASS_NAMES[name] ?? name;
