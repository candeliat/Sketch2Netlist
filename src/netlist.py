"""Aşama 7 — Netlist yazıcı (bizim kodumuz): elemanlar + değerler + düğümler + uç rolleri → SPICE, JSON, malzeme listesi.

Kurallar (dürüst çıktı için):
- Okunamayan değer uydurulmaz: .param ile varsayılan konur ve satırda "VARSAYILAN" diye işaretlenir.
- İkiden az düğüme bağlı eleman yorum satırına alınır (simülasyonu bozar; neden yazılır).
- Simülasyonda karşılığı olmayan sınıflar (entegre, mantık kapısı, anahtar, lamba...) yorum olarak listelenir.
- Toprak yoksa ilk kaynağın − ucu 0 düğümü seçilir ve uyarı yazılır.
"""
import json
import re

from src import ocr, supply

SPICE_PREFIX = {"resistor": "R", "capacitor.unpolarized": "C", "capacitor.polarized": "C", "inductor": "L",
                "diode": "D", "diode.light_emitting": "D", "transistor.bjt": "Q", "transistor.fet": "M",
                "voltage.dc": "V", "voltage.battery": "V", "voltage.ac": "V", "current.dc": "I", "current.ac": "I",
                "operational_amplifier": "X"}
# Değer okunamazsa konan varsayılanlar. Neden bu değerler: yaygın ders devrelerinde tipik büyüklükler; çalışma noktası
# analizi çözülebilsin diye. Hepsi çıktıda "VARSAYILAN" diye işaretlenir.
DEFAULT_VALUES = {"R": 1e3, "C": 1e-6, "L": 1e-3, "V": 5.0, "I": 1e-3}
AC_AMPLITUDE, AC_FREQUENCY = {"voltage.ac": 1.0, "current.ac": 1e-3}, 1e3  # Değeri okunamayan AC kaynak: 1 V ya da 1 mA, 1 kHz sinüs.
# SPICE ön ekleri (SPICE'ta "M" mili demektir; mega "Meg").
SPICE_SUFFIXES = (("T", 1e12), ("G", 1e9), ("Meg", 1e6), ("k", 1e3), ("", 1.0), ("m", 1e-3), ("u", 1e-6), ("n", 1e-9),
                  ("p", 1e-12), ("f", 1e-15))
# Bilinen PNP parça adları (OCR'ın okuduğu yakındaki yazıdan). Neden liste: ok yönünü çizimden çıkarmak güvenilmez;
# ders şemalarında parça adı sık yazılıyor. Listede yoksa NPN varsayılır (uyarıyla).
PNP_PART_RE = re.compile(r"^(BC55[6-9]|BC560|BC32[78]|BC807|2N390[56]|2N2907|2N4403|2N5401|TIP(30|32|34|42|117|12[5-7]|147)"
                         r"|BD1(36|38|40)|BD24[24]|2N2955|MJ2955|A1015|S8550|S901[25])", re.I)
# Transistör parça adı biçimi (PNP listesinde yoksa NPN demektir). Neden: TIP31C gibi bilinen bir ad okunmuşsa NPN de ölçülmüş
# sayılır; hiçbir ad okunmamışsa NPN yalnız varsayımdır (uyarı yazılır).
PART_RE = re.compile(r"^(TIP|BC|BD|BF|2N|MJE?|S8|S9)\d", re.I)
# Yakındaki parça adı araması: transistör kutusunun uzun kenarının bu katı kadar uzaklık.
PART_SEARCH_DISTANCE = 1.5
# Varsayılan modeller (ad → satır). Neden genel modeller: parça adı çoğu şemada yok; çalışma noktası için yeterli.
MODELS = {"DMOD": ".model DMOD D", "QNPN": ".model QNPN NPN(BF=100)", "QPNP": ".model QPNP PNP(BF=100)",
          "NMOD": ".model NMOD NMOS(LEVEL=1 VTO=2 KP=0.1)"}
# ngspice günlüğündeki hata türleri (sırayla aranır; ilk uyan yazılır). "error = 7" hariç: MOS model tablosunun olağan çıktısı.
NGSPICE_ERRORS = (("bos_devre", r"pl_dvecs != null"), ("kisa_devre", r"shorted vcvs"), ("tekil_matris", r"singular matrix"),
                  ("dc_yolu_yok", r"no dc path"), ("zaman_adimi", r"timestep too small"),
                  ("yakinsamadi", r"iteration limit|no convergence"), ("sozdizimi", r"error(?! = \d)|unknown|unrecognized|syntax"))
# Simülasyona girmeyen iki uçlu sınıfların uyarıda yazılan adları.
SKIPPED_NAMES = {"other_component": "Tanınmayan bir eleman (ölçü aleti olabilir)", "switch": "Anahtar", "lamp": "Lamba"}
THREE_PIN = {"transistor.bjt", "transistor.fet", "operational_amplifier"}
# Her düğüme toprağa 1 TΩ ekler. Neden: boşta düğüm varken çözüm bulunabilsin; devre akımlarını ölçülebilir biçimde değiştirmez.
# Hatayı gizlememesi için yalnız boşta düğüm varken ve uyarıyla eklenir.
RSHUNT_LINE = ".options rshunt=1e12"
# İdeal op-amp: girişler arası farkı 1e5 kazançla çıkışa veren bağımlı kaynak (besleme uçları yok sayılır).
OPAMP_SUBCKT = (".subckt OPAMP arti eksi cikis", "E1 cikis 0 arti eksi 1e5", ".ends OPAMP")


def spice_number(value):
    """Sayıyı SPICE yazımına çevirir: 4700 → "4.7k", 1e-6 → "1u", 2e6 → "2Meg"."""
    if value == 0:
        return "0"
    for suffix, scale in SPICE_SUFFIXES:
        if abs(value) >= scale * 0.9999:
            return f"{value / scale:.4g}{suffix}"
    return f"{value:.4g}"


def text_labels(texts, detections):
    """OCR yazılarından her elemanın adı ve değeri: {tespit sırası: {"ad", "deger"}} (ocr.match_texts ile)."""
    component_index = [i for i, d in enumerate(detections) if d["sinif"] not in ocr.NOT_COMPONENTS]
    components = [detections[i] for i in component_index]
    labels = {}
    for match in ocr.match_texts(texts, components):
        label = labels.setdefault(component_index[match["eleman"]], {})
        text = texts[match["yazi"]]["metin"]
        if match["tur"] == "ad":
            label["ad"] = ocr.parse_reference(text)["ad"]
        else:
            label["deger"] = ocr.read_value(text, components[match["eleman"]]["sinif"])
    return labels


def transistor_type(texts, box):
    """Yakında okunan parça adından transistör tipi: "pnp", "npn" (bilinen ad) ya da None (ad okunmadı)."""
    reach = PART_SEARCH_DISTANCE * max(box[2] - box[0], box[3] - box[1])
    parts = [ocr.normalize_text(t["metin"]) for t in texts if ocr.box_distance(t["kutu"], box) <= reach]
    if any(PNP_PART_RE.match(p) for p in parts):
        return "pnp"
    return "npn" if any(PART_RE.match(p) for p in parts) else None


def classify_log(text, returncode):
    """ngspice günlüğünden sonuç: "basarili" ya da hata türü. "singular" uyarısı da hatadır: tablo basılsa bile akımlar anlamsız çıkıyor."""
    lowered = text.lower()
    for name, pattern in NGSPICE_ERRORS:
        if re.search(pattern, lowered):
            return name
    return "basarili" if returncode == 0 else "diger"


def node_names(nets, detections, roles, supplies):
    """Düğüm numarası → SPICE adı. Çıktı: (sözlük, uyarılar).

    0 düğümü sırasıyla: toprak sembolü ya da "GND" yazısı, ilk kaynağın − ucu, besleme hattı dışındaki en kalabalık düğüm.
    """
    nodes = nets["dugumler"]
    ground = {n for n, members in nodes.items() if any(detections[m]["sinif"] == "gnd" for m in members)}
    ground |= {n for n, info in supplies.items() if info["tur"] == "toprak"}
    rest = [n for n in sorted(nodes, key=str) if n not in supplies]
    warnings = []
    if not ground:
        sources = [i for i, d in enumerate(detections) if d["sinif"].startswith("voltage") and "eksi" in roles.get(i, {})]
        if sources:
            ground = {roles[sources[0]]["eksi"][0]}
            warnings.append("Şemada toprak bulunamadı; ilk kaynağın − ucu 0 düğümü seçildi.")
        elif rest:
            # Neden en kalabalık düğüm: SPICE 0 düğümü olmadan çözemez; ortak hat genelde en çok elemana değen düğümdür.
            ground = {max(rest, key=lambda n: len(nodes[n]))}
            warnings.append("Şemada toprak ya da bağlantısı tam bir kaynak bulunamadı; en çok elemanın bağlı olduğu düğüm 0 seçildi.")
    names, counter = {}, 0
    for node in sorted(nodes, key=str):
        if node in ground:
            names[node] = "0"
        else:
            counter += 1
            names[node] = f"N{counter}"
    return names, warnings


def element_name(prefix, label, used):
    """OCR adı uygunsa onu (R1), değilse sıradaki boş adı verir; adlar tekil kalır."""
    name = (label or {}).get("ad")
    if name and name[0].upper() == prefix[0] and name.upper() not in used:
        used.add(name.upper())
        return name, "ocr"
    k = 1
    while f"{prefix}{k}".upper() in used:
        k += 1
    used.add(f"{prefix}{k}".upper())
    return f"{prefix}{k}", "otomatik"


# SPICE satırındaki uç sırası (rol adlarıyla). Kutupsuz iki uçlularda u1, u2.
PIN_ORDER = {"R": ("u1", "u2"), "L": ("u1", "u2"), "C": ("u1", "u2"), "C+": ("arti", "eksi"), "D": ("anot", "katot"),
             "Q": ("kollektor", "baz", "emetor"), "M": ("kollektor", "baz", "emetor"), "V": ("arti", "eksi"),
             "I": ("giren", "cikan"),  # SPICE'ta akım birinci düğümden kaynağın içinden ikinciye akar: ok ikinci düğüme bakar
             "X": ("arti", "eksi", "cikis")}


def value_text(prefix, cls, label, name, params):
    """Elemanın SPICE değer alanı ve kaynağı ("ocr" / "elle" / "varsayilan"). Okunamayan değer .param ile işaretlenir."""
    value = (label or {}).get("deger")
    if value and ocr.value_fits_class(value, cls):
        number = value["value"]
        return (f"SIN(0 {spice_number(number)} {spice_number(AC_FREQUENCY)})" if cls in AC_AMPLITUDE else spice_number(number)), label.get("kaynak", "ocr")
    if cls in AC_AMPLITUDE:
        return f"SIN(0 {spice_number(AC_AMPLITUDE[cls])} {spice_number(AC_FREQUENCY)})", "varsayilan"
    params.append(f".param {name}_deger={spice_number(DEFAULT_VALUES[prefix])} ; VARSAYILAN: değer okunamadı")
    return f"{{{name}_deger}}", "varsayilan"


def model_name(prefix, cls, pnp):
    """Yarı iletken elemanın model adı (D, Q, M için); diğerlerinde boş."""
    if prefix == "D":
        return "DMOD"
    if prefix == "Q":
        return "QPNP" if pnp else "QNPN"
    return "NMOD" if prefix == "M" else ""


def build_element(index, det, role_map, label, names, used, params, texts):
    """Tek elemanın netlist kaydı: {"ad", "sinif", "uclar": {rol: düğüm adı}, "deger", "kaynaklar", "uyarilar", "satir"}."""
    cls, prefix = det["sinif"], SPICE_PREFIX[det["sinif"]]
    name, name_source = element_name(prefix, label, used)
    order = PIN_ORDER["C+" if cls == "capacitor.polarized" else prefix]
    pins = {role: names[node] for role, (node, _) in role_map.items() if node in names}
    if prefix in "RCL" and cls != "capacitor.polarized":
        pins = {f"u{k}": names[node] for k, (node, _) in enumerate(role_map.values(), 1) if node in names}
    record = {"no": index, "ad": name, "sinif": cls, "uclar": pins, "yontemler": {r: m for r, (_, m) in role_map.items()},
              "ad_kaynagi": name_source, "uyarilar": []}
    distinct = set(pins.values())
    if len(distinct) < 2 or any(role not in pins for role in order[:2]):
        record["uyarilar"].append("bağlantısı eksik; netliste yorum olarak yazıldı")
        record["satir"] = f"* {name} ({cls}): bağlantısı eksik, uçlar: {pins}"
        return record
    nodes = [pins.get(role, f"NC_{name}_{role}") for role in order]
    kind = transistor_type(texts, det["kutu"]) if prefix == "Q" else None
    pnp = kind == "pnp"
    if prefix == "Q":
        record["tip_kaynagi"] = "parca_adi" if kind else "varsayilan"
        if kind is None:
            record["uyarilar"].append("NPN varsayıldı (parça adı okunmadı)")
    value, record["deger_kaynagi"] = ("", "yok") if prefix in "DQMX" else value_text(prefix, cls, label, name, params)
    tail = "OPAMP" if prefix == "X" else model_name(prefix, cls, pnp) or value
    if prefix == "M":
        nodes = nodes + [nodes[2]]  # gövde kaynağa bağlı
    if prefix in DEFAULT_VALUES:  # sayısal değer: konumlu çıktı (falstad.py) için
        read = (label or {}).get("deger") if record["deger_kaynagi"] != "varsayilan" else None
        record["sayi"] = read["value"] if read else AC_AMPLITUDE.get(cls, DEFAULT_VALUES[prefix])
    record["deger"], record["satir"] = value, " ".join([name, *nodes, tail])
    return record


def unwired_elements(detections, nets):
    """Hiçbir tele değmeyen eleman öbekleri: sıra kümesi. Neden: ok, harf gibi yanlış tespitler netliste eleman olarak giriyordu.

    Öbek düzeyinde bakılır: aralarında tel olmadan birbirine değen iki eleman, öbekteki bir düğüm tele değiyorsa kalır.
    """
    wired = {n for n in nets["tel_dugum"] if n is not None}
    group = {i: i for i in range(len(detections))}

    def root(i):
        """Elemanın öbek temsilcisi (birleşim-bul)."""
        while group[i] != i:
            i = group[i]
        return i
    for members in nets["dugumler"].values():
        for other in members[1:]:
            group[root(other)] = root(members[0])
    alive = {root(members[0]) for node, members in nets["dugumler"].items() if node in wired and members}
    return {i for i in range(len(detections)) if root(i) not in alive}


def supply_lines(supplies, names, elements, used):
    """Besleme yazılarından kaynak satırları: ([satır], [uyarı]). Aynı düğümde zaten kaynak varsa eklenmez (paralel kaynak çözülemez)."""
    driven = {pin for e in elements if e["sinif"].startswith("voltage") for pin in e["uclar"].values()} | {"0"}
    lines, warnings = [], []
    for node, info in supplies.items():
        if info["tur"] != "kaynak" or names.get(node, "0") in driven:
            continue
        driven.add(names[node])
        name, _ = element_name("V", None, used)
        voltage = info["gerilim"] if info["gerilim"] is not None else DEFAULT_VALUES["V"]
        note = "" if info["gerilim"] is not None else " ; VARSAYILAN: gerilim yazılmamış"
        lines.append(f"{name} {names[node]} 0 {voltage:g}{note}")
        warnings.append(f"{name}: \"{info['yazi']}\" yazısından eklenen besleme kaynağı.")
    return lines, warnings


def build(detections, nets, roles, texts, use_supplies=True, values=None):
    """Bütün netlist: {"elemanlar", "atlananlar", "uyarilar", "besleme" (yazılardan eklenen kaynak satırları), "spice"}. Girdi: tespitler, extract_nets, roller, OCR yazıları.

    use_supplies: "GND" ve "+12V" yazıları toprak/kaynak olarak kullanılsın mı (ölçümde kapatılabilsin diye ayar).
    values: elle girilen değerler {eleman sırası: ocr.parse_value çıktısı}; OCR'ın okuduğunun yerine geçer.
    """
    supplies = supply.supply_nodes(detections, nets, texts) if use_supplies else {}
    dropped, unwired = set(nets.get("atilan", ())), unwired_elements(detections, nets)
    # Tele değmeyen elemanların düğümleri (ör. sahte toprak) 0 düğümü seçimine de katılmaz.
    linked = {**nets, "dugumler": {n: m for n, m in nets["dugumler"].items() if not set(m) <= unwired}}
    names, warnings = node_names(linked, detections, {i: r for i, r in roles.items() if i not in unwired}, supplies)
    labels, used, params, elements, skipped = text_labels(texts, detections), set(), [], [], []
    for index, value in (values or {}).items():
        labels[index] = {**labels.get(index, {}), "deger": value, "kaynak": "elle"}
    for index, det in enumerate(detections):
        if index in nets.get("saran", ()):  # trafo, röle: içindekiler tek tek sayılır, kendisi kullanıcıya bildirilir
            skipped.append({"no": index, "sinif": det["sinif"], "neden": "başka elemanları sarıyor (trafo ya da röle olabilir)"})
        if index in dropped:  # fazla kutu: başka bir kutuyla aynı eleman
            continue
        if index in unwired and det["sinif"] not in ocr.NOT_COMPONENTS:
            skipped.append({"no": index, "sinif": det["sinif"], "neden": "hiçbir tele bağlı değil"})
        elif det["sinif"] in SPICE_PREFIX:
            elements.append(build_element(index, det, roles.get(index, {}), labels.get(index), names, used, params, texts))
        elif det["sinif"] not in ocr.NOT_COMPONENTS | {"gnd"}:
            skipped.append({"no": index, "sinif": det["sinif"]})
    sources, notes = supply_lines(supplies, names, elements, used)
    warnings += notes
    warnings += open_circuit_warnings(skipped, linked["dugumler"], names)
    floating = floating_warning(elements, sources)
    params += [RSHUNT_LINE] if floating else []
    warnings += floating
    return {"elemanlar": elements, "atlananlar": skipped, "uyarilar": warnings, "besleme": sources,
            "spice": spice_text(elements, skipped, params, warnings, sources)}


def spice_text(elements, skipped, params, warnings, sources=()):
    """SPICE metni: başlık, uyarılar, parametreler, elemanlar, modeller, op-amp alt devresi, .op analizi."""
    lines = ["* Sketch2Netlist — el çiziminden otomatik çıkarılan netlist", *(f"* UYARI: {w}" for w in warnings)]
    lines += [f"* SİMÜLASYON DIŞI: {s['sinif']} (tespit {s['no']}{', ' + s['neden'] if 'neden' in s else ''})" for s in skipped]
    lines += params + [e["satir"] for e in elements] + list(sources)
    tokens = {token for e in elements if not e["satir"].startswith("*") for token in e["satir"].split()}
    lines += [line for model, line in MODELS.items() if model in tokens]
    if "OPAMP" in tokens:
        lines += list(OPAMP_SUBCKT)
    return "\n".join(lines + [".op", ".end", ""])


def floating_nodes(elements, sources):
    """0 düğümüne doğru akım yolu olmayan SPICE düğümleri (sıralı liste). Kondansatör, akım kaynağı, transistör kapısı ve op-amp girişi yol sayılmaz.

    Neden: SPICE bu düğümlerin gerilimini hesaplayamaz ("singular matrix"); çoğunlukla fotoğrafta kopuk kalan bir telin izidir.
    """
    links, nodes = [line.split()[1:3] for line in sources], {"0"}
    for element in elements:
        if element["satir"].startswith("*"):
            continue
        pins = dict(element["uclar"])
        nodes |= set(element["satir"].split()[1:4]) if element["sinif"] in THREE_PIN else set(pins.values())
        if element["sinif"] == "operational_amplifier":
            links += [[pins["cikis"], "0"]] if "cikis" in pins else []
        elif not element["sinif"].startswith(("capacitor", "current")):
            conducting = [node for role, node in pins.items() if not (element["sinif"] == "transistor.fet" and role == "baz")]
            links += [[conducting[0], other] for other in conducting[1:]]
    grounded, size = {"0"}, 0
    while len(grounded) != size:
        size = len(grounded)
        grounded |= {node for link in links if grounded & set(link) for node in link}
    return sorted(nodes - grounded)


def open_circuit_warnings(skipped, node_members, names):
    """Simülasyona girmeyen ama iki ayrı düğüme bağlı elemanlar (ampermetre, anahtar, lamba) için uyarılar.

    Neden: bu elemanlar netlistte olmadığından devre orada açık kalır; kullanıcı söylenmezse sıfır akımı okuma hatası sanır.
    """
    warnings = []
    for item in skipped:
        nodes = sorted({names[n] for n, members in node_members.items() if item["no"] in members and n in names})
        if "neden" not in item and len(nodes) == 2:
            warnings.append(f"{SKIPPED_NAMES.get(item['sinif'], item['sinif'])} simülasyona girmiyor; devre {nodes[0]} ile {nodes[1]} arasında açık kalıyor.")
    return warnings


def floating_warning(elements, sources):
    """Topraktan kopuk düğüm varsa uyarı listesi (en çok bir metin): düğümler ve onlara bağlı elemanlar."""
    floating = set(floating_nodes(elements, sources))
    if not floating:
        return []
    names = sorted({e["ad"] for e in elements if not e["satir"].startswith("*") and floating & set(e["satir"].split()[1:4])})
    return [f"Toprağa doğru akım yolu olmayan düğüm var: {', '.join(sorted(floating))} ({', '.join(names)}). Kopuk bir tel olabilir, bağlantıları "
            "denetleyin. Simülasyon çözülebilsin diye bu düğümler 1 TΩ ile toprağa bağlandı (rshunt)."]


def bill_of_materials(netlist):
    """Malzeme listesi: [{"ad", "sinif", "deger", "deger_kaynagi"}], ada göre sıralı."""
    return sorted(({"ad": e["ad"], "sinif": e["sinif"], "deger": e.get("deger", ""), "deger_kaynagi": e.get("deger_kaynagi", "yok")}
                   for e in netlist["elemanlar"]), key=lambda r: (r["ad"][0], len(r["ad"]), r["ad"]))


def count_parts(netlist):
    """Adetli malzeme listesi: [{"sinif", "deger", "adet", "adlar"}]. Okunamayan değer "?" yazılır, varsayılanla karıştırılmaz."""
    groups = {}
    for row in bill_of_materials(netlist):
        value = "?" if row["deger_kaynagi"] == "varsayilan" else row["deger"]
        groups.setdefault((row["sinif"], value), []).append(row["ad"])
    return [{"sinif": cls, "deger": value, "adet": len(names), "adlar": ", ".join(names)} for (cls, value), names in groups.items()]


def to_json(netlist):
    """Netlistin JSON metni: elemanlar (ad, tür, değer, uç → düğüm) ve düğümler (düğüm → bağlı uçlar, "R1.u1" biçiminde)."""
    fields = ("ad", "sinif", "deger", "deger_kaynagi", "uclar", "uyarilar")
    nodes = {}
    for element in netlist["elemanlar"]:
        for role, node in element["uclar"].items():
            nodes.setdefault(node, []).append(f"{element['ad']}.{role}")
    return json.dumps({"elemanlar": [{k: e.get(k) for k in fields} for e in netlist["elemanlar"]], "dugumler": nodes,
                       "besleme": netlist["besleme"],
                       "atlananlar": netlist["atlananlar"], "uyarilar": netlist["uyarilar"]}, ensure_ascii=False, indent=2)
