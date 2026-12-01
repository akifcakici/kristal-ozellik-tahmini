# 150 Soruluk MOF Knowledge Graph–GraphRAG Karşılaştırma Seti

Bu liste dondurulmuş test setidir. Sorular iki sisteme de aynı biçimde sorulmalıdır; test sorularına bakarak prompt ayarı yapılmamalıdır.

## Dağılım

| Kategori | Soru sayısı |
|---|---:|
| Doğrudan özellik / nokta arama | 38 |
| Çok aşamalı / ilişkisel arama | 45 |
| Küresel / topluluk / trend | 45 |
| Bulanık / anlamsal / serbest metin | 22 |
| **Toplam** | **150** |

Not: Aşağıdaki cevap anahtarı insan denetimi içindir. Sistemlere yalnız `question` alanı verilmelidir.

## 1. Doğrudan Özellik / Nokta Arama

### F001 — alias_to_csd

**Soru:** 'MROF-1' adlı MOF'un kanonik CSD refcode'u nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"alias": "MROF-1", "csd_refcode": "ABEXEN", "doi": "10.1039/C6TA07939C"}`

### F002 — alias_to_csd

**Soru:** 'DUT-49(Cu)' adlı MOF'un kanonik CSD refcode'u nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"alias": "DUT-49(Cu)", "csd_refcode": "ACOCOM", "doi": "10.1039/c2cc34840c"}`

### F003 — alias_to_csd

**Soru:** 'PCN-200-ac' adlı MOF'un kanonik CSD refcode'u nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"alias": "PCN-200-ac", "csd_refcode": "ADABAK", "doi": "10.1002/anie.201202992"}`

### F004 — alias_to_csd

**Soru:** 'ULMOF-1' adlı MOF'un kanonik CSD refcode'u nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"alias": "ULMOF-1", "csd_refcode": "AHEMOQ", "doi": "10.1021/cg8014157"}`

### F005 — alias_to_csd

**Soru:** 'SNU-50' adlı MOF'un kanonik CSD refcode'u nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"alias": "SNU-50", "csd_refcode": "ALAMUW", "doi": "10.1002/chem.201002135"}`

### F006 — alias_to_csd

**Soru:** 'UMCM-151' adlı MOF'un kanonik CSD refcode'u nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"alias": "UMCM-151", "csd_refcode": "ANUGEW", "doi": "10.1021/ja107423k"}`

### F007 — alias_to_csd

**Soru:** 'NiMOF-74' adlı MOF'un kanonik CSD refcode'u nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"alias": "NiMOF-74", "csd_refcode": "AQUCOG", "doi": "10.1039/C6CC04808K"}`

### F008 — alias_to_csd

**Soru:** 'MIL-68' adlı MOF'un kanonik CSD refcode'u nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"alias": "MIL-68", "csd_refcode": "ATOTIM", "doi": "10.1039/b312589k"}`

### F009 — alias_to_csd

**Soru:** 'JUC-199' adlı MOF'un kanonik CSD refcode'u nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"alias": "JUC-199", "csd_refcode": "AVEQID", "doi": "10.1039/C6TA05098K"}`

### F010 — alias_to_csd

**Soru:** 'LIFM-40' adlı MOF'un kanonik CSD refcode'u nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"alias": "LIFM-40", "csd_refcode": "ASOVEL", "doi": "10.1021/acs.inorgchem.6b00429"}`

### F011 — computational_property

**Soru:** CSD ACITAK için hesaplamalı 'Band gap (eV)' değeri nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"csd_refcode": "ACITAK", "doi": "10.1039/C7CE01193H", "property": "Band gap (eV)", "value": 2.441578}`

### F012 — computational_property

**Soru:** CSD DUQSEO için hesaplamalı 'density [g/cm^3]' değeri nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"csd_refcode": "DUQSEO", "doi": "10.1039/b919243c", "property": "density [g/cm^3]", "value": 1.73065}`

### F013 — computational_property

**Soru:** CSD KEJBOQ için hesaplamalı 'CO2 uptake at LP (mol/kg)' değeri nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"csd_refcode": "KEJBOQ", "doi": "10.1021/ic990022q", "property": "CO2 uptake at LP (mol/kg)", "value": 3.4096417365}`

### F014 — computational_property

**Soru:** CSD WAQTEQ için hesaplamalı 'CO2 uptake at HP (mol/kg)' değeri nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"csd_refcode": "WAQTEQ", "doi": "10.1021/acs.cgd.7b00119", "property": "CO2 uptake at HP (mol/kg)", "value": 16.7935573969}`

### F015 — computational_property

**Soru:** CSD HUNBEX için hesaplamalı 'CH4 uptake at HP (mol/kg)' değeri nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"csd_refcode": "HUNBEX", "doi": "10.1016/S1293-2558(02)01307-9", "property": "CH4 uptake at HP (mol/kg)", "value": 2.0789051143}`

### F016 — computational_property

**Soru:** CSD ZOQFIW için hesaplamalı 'Largest included sphere diameter (A)' değeri nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"csd_refcode": "ZOQFIW", "doi": "10.1039/C4CE01126K", "property": "Largest included sphere diameter (A)", "value": 7.50517}`

### F017 — computational_property

**Soru:** CSD ALEJIM için hesaplamalı 'total_SA_gravimetric' değeri nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"csd_refcode": "ALEJIM", "doi": "10.1021/acs.chemmater.5b03999", "property": "total_SA_gravimetric", "value": 3594.3419330321326}`

### F018 — computational_property

**Soru:** CSD MUHPOV için hesaplamalı 'Metal types' değeri nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"csd_refcode": "MUHPOV", "doi": "10.1016/j.inoche.2009.08.011", "property": "Metal types", "value": "In"}`

### F019 — computational_property

**Soru:** CSD FAFGAU için hesaplamalı 'Crystal system' değeri nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"csd_refcode": "FAFGAU", "doi": "10.1107/S0108270186091710", "property": "Crystal system", "value": "monoclinic"}`

### F020 — computational_property

**Soru:** CSD GOCMIW için hesaplamalı 'Space group' değeri nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"csd_refcode": "GOCMIW", "doi": "10.1016/j.ica.2013.12.003", "property": "Space group", "value": "P-1"}`

### F021 — geometric_descriptor

**Soru:** CSD CAVTOK için geometrik tanımlayıcı 'Unitcell_volume' değeri nedir?

**Cevap anahtarı:** `{"csd_refcode": "CAVTOK", "descriptor": "Unitcell_volume", "value": 1555.26}`

### F022 — geometric_descriptor

**Soru:** CSD LUXQAY için geometrik tanımlayıcı 'Density' değeri nedir?

**Cevap anahtarı:** `{"csd_refcode": "LUXQAY", "descriptor": "Density", "value": 1.59906}`

### F023 — geometric_descriptor

**Soru:** CSD NOQKOV için geometrik tanımlayıcı 'POAV_cm^3/g' değeri nedir?

**Cevap anahtarı:** `{"csd_refcode": "NOQKOV", "descriptor": "POAV_cm^3/g", "value": 0.371663}`

### F024 — geometric_descriptor

**Soru:** CSD FOXGEF için geometrik tanımlayıcı 'PONAV_cm^3/g' değeri nedir?

**Cevap anahtarı:** `{"csd_refcode": "FOXGEF", "descriptor": "PONAV_cm^3/g", "value": 0.0}`

### F025 — geometric_descriptor

**Soru:** CSD HOQYIW için geometrik tanımlayıcı 'ASA_m^2/g' değeri nedir?

**Cevap anahtarı:** `{"csd_refcode": "HOQYIW", "descriptor": "ASA_m^2/g", "value": 0.0}`

### F026 — geometric_descriptor

**Soru:** CSD ODEJAI için geometrik tanımlayıcı 'NASA_m^2/g' değeri nedir?

**Cevap anahtarı:** `{"csd_refcode": "ODEJAI", "descriptor": "NASA_m^2/g", "value": 0.0}`

### F027 — geometric_descriptor

**Soru:** CSD MAJBAA için geometrik tanımlayıcı 'Largest_free_sphere' değeri nedir?

**Cevap anahtarı:** `{"csd_refcode": "MAJBAA", "descriptor": "Largest_free_sphere", "value": 1.05176}`

### F028 — geometric_descriptor

**Soru:** CSD LABJUV için geometrik tanımlayıcı 'Largest_included_sphere_along_free_path' değeri nedir?

**Cevap anahtarı:** `{"csd_refcode": "LABJUV", "descriptor": "Largest_included_sphere_along_free_path", "value": 5.11324}`

### F029 — water_stability

**Soru:** CSD IMEDOV için yayımlanmış su kararlılığı etiketi nedir? Kaynak DOI'yi ver.

**Cevap anahtarı:** `{"csd_refcode": "IMEDOV", "doi": "10.1002/anie.201600185", "water_stability": "Stable"}`

### F030 — water_stability

**Soru:** CSD EWAWAC için yayımlanmış su kararlılığı etiketi nedir? Kaynak DOI'yi ver.

**Cevap anahtarı:** `{"csd_refcode": "EWAWAC", "doi": "10.1039/C6CE01790H", "water_stability": "Stable"}`

### F031 — water_stability

**Soru:** CSD OJAWII için yayımlanmış su kararlılığı etiketi nedir? Kaynak DOI'yi ver.

**Cevap anahtarı:** `{"csd_refcode": "OJAWII", "doi": "10.1021/acs.inorgchem.0c00201", "water_stability": "Unstable"}`

### F032 — water_stability

**Soru:** CSD NUDMUW için yayımlanmış su kararlılığı etiketi nedir? Kaynak DOI'yi ver.

**Cevap anahtarı:** `{"csd_refcode": "NUDMUW", "doi": "10.1002/anie.201411862", "water_stability": "Stable"}`

### F033 — water_stability

**Soru:** CSD BASTAS için yayımlanmış su kararlılığı etiketi nedir? Kaynak DOI'yi ver.

**Cevap anahtarı:** `{"csd_refcode": "BASTAS", "doi": "10.1039/c0dt00579g", "water_stability": "Stable"}`

### F034 — experimental_property

**Soru:** CSD CUVVOG için deneysel 'BET Surface Area' değeri, birimi ve ölçüm koşulu nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"condition": "Not specified", "csd_refcode": "CUVVOG", "doi": "10.1039/C5CC08210B", "property": "BET Surface Area", "unit": "m2 g-1", "value": "1137"}`

### F035 — experimental_property

**Soru:** CSD BOSHIC için deneysel 'Methane Uptake' değeri, birimi ve ölçüm koşulu nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"condition": "35 bar and 298 K", "csd_refcode": "BOSHIC", "doi": "10.1039/C4RA07219G", "property": "Methane Uptake", "unit": "cm3(STP) per cm3", "value": "160"}`

### F036 — experimental_property

**Soru:** CSD RAYMIP için deneysel 'CO2 Uptake' değeri, birimi ve ölçüm koşulu nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"condition": "273 K and 1 atm", "csd_refcode": "RAYMIP", "doi": "10.1039/c2cc32347h", "property": "CO2 Uptake", "unit": "cm3 g-1", "value": "44.1"}`

### F037 — experimental_property

**Soru:** CSD DUPJAB için deneysel 'Pore Volume' değeri, birimi ve ölçüm koşulu nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"condition": "Fully desolvated structure", "csd_refcode": "DUPJAB", "doi": "10.1021/acs.cgd.5b00473", "property": "Pore Volume", "unit": "%", "value": "54.9"}`

### F038 — experimental_property

**Soru:** CSD EQETAX için deneysel 'Methane Uptake' değeri, birimi ve ölçüm koşulu nedir? Kaynak DOI'yi de ver.

**Cevap anahtarı:** `{"condition": "1 bar and 273 K", "csd_refcode": "EQETAX", "doi": "10.1039/C5CE00612K", "property": "Methane Uptake", "unit": "cm3 g−1", "value": "50.3"}`

## 2. Çok Aşamalı / İlişkisel Arama

### M001 — alias_profile_publication

**Soru:** 'Ca-PiPhtA-I' adını önce kanonik CSD kaydına eşleştir; ardından 'Band gap (eV)' ve 'density [g/cm^3]' değerlerini ve kaynak DOI'yi ver.

**Cevap anahtarı:** `{"alias": "Ca-PiPhtA-I", "csd_refcode": "RIYWED", "doi": "10.1021/ja500356z", "property_1": "Band gap (eV)", "property_2": "density [g/cm^3]", "value_1": 3.024011, "value_2": 1.48698}`

### M002 — alias_profile_publication

**Soru:** '[Emim][Nd(2,5-tdc)2]' adını önce kanonik CSD kaydına eşleştir; ardından 'CO2 uptake at LP (mol/kg)' ve 'CO2 uptake at HP (mol/kg)' değerlerini ve kaynak DOI'yi ver.

**Cevap anahtarı:** `{"alias": "[Emim][Nd(2,5-tdc)2]", "csd_refcode": "IYOVOI", "doi": "10.1039/c1cc13297k", "property_1": "CO2 uptake at LP (mol/kg)", "property_2": "CO2 uptake at HP (mol/kg)", "value_1": 1.1128360911, "value_2": 4.8467372901}`

### M003 — alias_profile_publication

**Soru:** 'CPM-16-Co' adını önce kanonik CSD kaydına eşleştir; ardından 'CH4 uptake at HP (mol/kg)' ve 'Largest included sphere diameter (A)' değerlerini ve kaynak DOI'yi ver.

**Cevap anahtarı:** `{"alias": "CPM-16-Co", "csd_refcode": "WEBJIY", "doi": "10.1021/ja305181y", "property_1": "CH4 uptake at HP (mol/kg)", "property_2": "Largest included sphere diameter (A)", "value_1": 9.2011541659, "value_2": 16.85961}`

### M004 — alias_profile_publication

**Soru:** '[GdL(HCO2)(DMF)]n' adını önce kanonik CSD kaydına eşleştir; ardından 'total_SA_gravimetric' ve 'density [g/cm^3]' değerlerini ve kaynak DOI'yi ver.

**Cevap anahtarı:** `{"alias": "[GdL(HCO2)(DMF)]n", "csd_refcode": "NUCYER", "doi": "10.1039/C5DT00602C", "property_1": "total_SA_gravimetric", "property_2": "density [g/cm^3]", "value_1": 295.3239064781295, "value_2": 1.49997}`

### M005 — alias_profile_publication

**Soru:** '[Co2(ade)(μ6-BTeC)(μ-H2O)(H2O)2]·4(H2O)' adını önce kanonik CSD kaydına eşleştir; ardından 'pure_CO2_kH' ve 'pure_methane_kH' değerlerini ve kaynak DOI'yi ver.

**Cevap anahtarı:** `{"alias": "[Co2(ade)(μ6-BTeC)(μ-H2O)(H2O)2]·4(H2O)", "csd_refcode": "QUFKIN", "doi": "10.1021/acs.cgd.5b00218", "property_1": "pure_CO2_kH", "property_2": "pure_methane_kH", "value_1": 0.0207382, "value_2": 3.97139e-05}`

### M006 — alias_profile_publication

**Soru:** '{Gd2(DHBDC)3(DMF)42}n' adını önce kanonik CSD kaydına eşleştir; ardından 'Band gap (eV)' ve 'density [g/cm^3]' değerlerini ve kaynak DOI'yi ver.

**Cevap anahtarı:** `{"alias": "{Gd2(DHBDC)3(DMF)42}n", "csd_refcode": "ETEKAQ", "doi": "10.1039/c1ce05069a", "property_1": "Band gap (eV)", "property_2": "density [g/cm^3]", "value_1": 2.02241, "value_2": 1.13284}`

### M007 — alias_profile_publication

**Soru:** '[Zn2(ndc){(R)-man}(dmf)]·3DMF' adını önce kanonik CSD kaydına eşleştir; ardından 'CO2 uptake at LP (mol/kg)' ve 'CO2 uptake at HP (mol/kg)' değerlerini ve kaynak DOI'yi ver.

**Cevap anahtarı:** `{"alias": "[Zn2(ndc){(R)-man}(dmf)]·3DMF", "csd_refcode": "GACQAE", "doi": "10.1002/chem.201000522", "property_1": "CO2 uptake at LP (mol/kg)", "property_2": "CO2 uptake at HP (mol/kg)", "value_1": 1.0480175729, "value_2": 13.5911937464}`

### M008 — alias_profile_publication

**Soru:** '{[Zn(PA)(bpe)]·DMF}' adını önce kanonik CSD kaydına eşleştir; ardından 'CH4 uptake at HP (mol/kg)' ve 'Largest included sphere diameter (A)' değerlerini ve kaynak DOI'yi ver.

**Cevap anahtarı:** `{"alias": "{[Zn(PA)(bpe)]·DMF}", "csd_refcode": "YARBIE", "doi": "10.1021/cg2008057", "property_1": "CH4 uptake at HP (mol/kg)", "property_2": "Largest included sphere diameter (A)", "value_1": 2.9501741667, "value_2": 4.91122}`

### M009 — alias_profile_publication

**Soru:** 'ijZn4OIJCPMA)3]·benzene' adını önce kanonik CSD kaydına eşleştir; ardından 'total_SA_gravimetric' ve 'density [g/cm^3]' değerlerini ve kaynak DOI'yi ver.

**Cevap anahtarı:** `{"alias": "ijZn4OIJCPMA)3]·benzene", "csd_refcode": "JUJMOS", "doi": "10.1039/C5CE01074H", "property_1": "total_SA_gravimetric", "property_2": "density [g/cm^3]", "value_1": 1187.3530935022509, "value_2": 1.00404}`

### M010 — alias_profile_publication

**Soru:** 'H6[Cu3(H2O)6(P2W18O62)2(3-dpye)6]$28H2O' adını önce kanonik CSD kaydına eşleştir; ardından 'pure_CO2_kH' ve 'pure_methane_kH' değerlerini ve kaynak DOI'yi ver.

**Cevap anahtarı:** `{"alias": "H6[Cu3(H2O)6(P2W18O62)2(3-dpye)6]$28H2O", "csd_refcode": "GUHMIH", "doi": "10.1039/C5RA06204G", "property_1": "pure_CO2_kH", "property_2": "pure_methane_kH", "value_1": 2.87711e-05, "value_2": 9.27847e-06}`

### M011 — alias_water_publication

**Soru:** '{[Zn4(bptc)2(bpp)2]·3.5H2O}n' adının CSD eşleşmesini, su kararlılığı etiketini ve bu gözlemin DOI'sini birlikte ver.

**Cevap anahtarı:** `{"alias": "{[Zn4(bptc)2(bpp)2]·3.5H2O}n", "csd_refcode": "LABQIQ", "doi": "10.1039/c0dt00374c", "water_stability": "Stable"}`

### M012 — alias_water_publication

**Soru:** '{[Cd(CF3-bdc)(bpy)1.5]?1.5H2O}n' adının CSD eşleşmesini, su kararlılığı etiketini ve bu gözlemin DOI'sini birlikte ver.

**Cevap anahtarı:** `{"alias": "{[Cd(CF3-bdc)(bpy)1.5]?1.5H2O}n", "csd_refcode": "YIHBIC", "doi": "10.1039/c3ce40109j", "water_stability": "Stable"}`

### M013 — alias_water_publication

**Soru:** '[Cu3(TDPAH)(H2O)3]-13H2O8DMA' adının CSD eşleşmesini, su kararlılığı etiketini ve bu gözlemin DOI'sini birlikte ver.

**Cevap anahtarı:** `{"alias": "[Cu3(TDPAH)(H2O)3]-13H2O8DMA", "csd_refcode": "HIYGIH", "doi": "10.1039/C4CC00375F", "water_stability": "Stable"}`

### M014 — alias_water_publication

**Soru:** '[Dy2(tdc)3(H2O)4]' adının CSD eşleşmesini, su kararlılığı etiketini ve bu gözlemin DOI'sini birlikte ver.

**Cevap anahtarı:** `{"alias": "[Dy2(tdc)3(H2O)4]", "csd_refcode": "CIYZAM", "doi": "10.1021/cg7011342", "water_stability": "Stable"}`

### M015 — alias_water_publication

**Soru:** '{[MnII(urea)2(H2O)]2[NbIV(CN)8]}α' adının CSD eşleşmesini, su kararlılığı etiketini ve bu gözlemin DOI'sini birlikte ver.

**Cevap anahtarı:** `{"alias": "{[MnII(urea)2(H2O)]2[NbIV(CN)8]}α", "csd_refcode": "UVEWIC", "doi": "10.1021/cm102388q", "water_stability": "Unstable"}`

### M016 — alias_water_publication

**Soru:** 'catena-poly[palladium(II)-di-μ-acetato-κ4O:O']' adının CSD eşleşmesini, su kararlılığı etiketini ve bu gözlemin DOI'sini birlikte ver.

**Cevap anahtarı:** `{"alias": "catena-poly[palladium(II)-di-μ-acetato-κ4O:O']", "csd_refcode": "IZATUY", "doi": "10.1107/S0108270104016129", "water_stability": "Stable"}`

### M017 — alias_water_publication

**Soru:** 'Hg­(BTZPX)' adının CSD eşleşmesini, su kararlılığı etiketini ve bu gözlemin DOI'sini birlikte ver.

**Cevap anahtarı:** `{"alias": "Hg­(BTZPX)", "csd_refcode": "IXIREO", "doi": "10.1021/acs.cgd.6b01056", "water_stability": "Stable"}`

### M018 — alias_water_publication

**Soru:** '[{(2-iPrC6H4OK)6⊃H2O}·(diox)5]∞' adının CSD eşleşmesini, su kararlılığı etiketini ve bu gözlemin DOI'sini birlikte ver.

**Cevap anahtarı:** `{"alias": "[{(2-iPrC6H4OK)6⊃H2O}·(diox)5]∞", "csd_refcode": "JIVHIG", "doi": "10.1021/ic7018082", "water_stability": "Stable"}`

### M019 — alias_water_publication

**Soru:** '(Him)n[La(ip)2(H2O)]n' adının CSD eşleşmesini, su kararlılığı etiketini ve bu gözlemin DOI'sini birlikte ver.

**Cevap anahtarı:** `{"alias": "(Him)n[La(ip)2(H2O)]n", "csd_refcode": "DOJXIK", "doi": "10.1016/j.jssc.2008.05.011", "water_stability": "Stable"}`

### M020 — alias_water_publication

**Soru:** '[Zn(trz)I]∞' adının CSD eşleşmesini, su kararlılığı etiketini ve bu gözlemin DOI'sini birlikte ver.

**Cevap anahtarı:** `{"alias": "[Zn(trz)I]∞", "csd_refcode": "MOLVAL", "doi": "10.1016/j.jssc.2008.08.027", "water_stability": "Stable"}`

### M021 — filtered_extreme

**Soru:** 'Metal types' alanı tam olarak Zn olan MOF'lar içinde 'CO2 uptake at HP (mol/kg)' değeri en yüksek olan CSD kaydı hangisidir? Değeri ve DOI'yi ver.

**Cevap anahtarı:** `{"csd_refcodes": ["XAFFAN"], "dois": ["10.1002/ejic.201000415"], "maximum": 31.4115667485, "metal": "Zn", "property": "CO2 uptake at HP (mol/kg)"}`

### M022 — filtered_extreme

**Soru:** 'Metal types' alanı tam olarak Cu olan MOF'lar içinde 'CH4 uptake at HP (mol/kg)' değeri en yüksek olan CSD kaydı hangisidir? Değeri ve DOI'yi ver.

**Cevap anahtarı:** `{"csd_refcodes": ["BAZGAM"], "dois": ["10.1021/ic201376t"], "maximum": 39.9147146434, "metal": "Cu", "property": "CH4 uptake at HP (mol/kg)"}`

### M023 — filtered_extreme

**Soru:** 'Metal types' alanı tam olarak Cd olan MOF'lar içinde 'Band gap (eV)' değeri en yüksek olan CSD kaydı hangisidir? Değeri ve DOI'yi ver.

**Cevap anahtarı:** `{"csd_refcodes": ["AKAGIE"], "dois": ["10.1002/anie.201600123"], "maximum": 4.8918800000000005, "metal": "Cd", "property": "Band gap (eV)"}`

### M024 — filtered_extreme

**Soru:** 'Metal types' alanı tam olarak Co olan MOF'lar içinde 'Largest included sphere diameter (A)' değeri en yüksek olan CSD kaydı hangisidir? Değeri ve DOI'yi ver.

**Cevap anahtarı:** `{"csd_refcodes": ["ICAQIO"], "dois": ["10.1002/chem.201101383"], "maximum": 20.39112, "metal": "Co", "property": "Largest included sphere diameter (A)"}`

### M025 — filtered_extreme

**Soru:** 'Metal types' alanı tam olarak Ag olan MOF'lar içinde 'density [g/cm^3]' değeri en yüksek olan CSD kaydı hangisidir? Değeri ve DOI'yi ver.

**Cevap anahtarı:** `{"csd_refcodes": ["MOGYAI"], "dois": ["10.1023/A:1015139012938"], "maximum": 3.10553, "metal": "Ag", "property": "density [g/cm^3]"}`

### M026 — filtered_extreme

**Soru:** 'Metal types' alanı tam olarak Mn olan MOF'lar içinde 'CO2 uptake at LP (mol/kg)' değeri en yüksek olan CSD kaydı hangisidir? Değeri ve DOI'yi ver.

**Cevap anahtarı:** `{"csd_refcodes": ["TACWUS"], "dois": ["10.1016/j.micromeso.2015.04.035"], "maximum": 9.0830309888, "metal": "Mn", "property": "CO2 uptake at LP (mol/kg)"}`

### M027 — filtered_extreme

**Soru:** 'Metal types' alanı tam olarak Ni olan MOF'lar içinde 'total_SA_gravimetric' değeri en yüksek olan CSD kaydı hangisidir? Değeri ve DOI'yi ver.

**Cevap anahtarı:** `{"csd_refcodes": ["IDEYOF"], "dois": ["10.1021/ic0106017"], "maximum": 5802.033534665702, "metal": "Ni", "property": "total_SA_gravimetric"}`

### M028 — filtered_extreme

**Soru:** 'Metal types' alanı tam olarak Fe olan MOF'lar içinde 'pure_CO2_kH' değeri en yüksek olan CSD kaydı hangisidir? Değeri ve DOI'yi ver.

**Cevap anahtarı:** `{"csd_refcodes": ["WUCRUH"], "dois": ["10.1016/S1293-2558(02)01381-X"], "maximum": 0.0189981, "metal": "Fe", "property": "pure_CO2_kH"}`

### M029 — filtered_extreme

**Soru:** 'Metal types' alanı tam olarak Tb olan MOF'lar içinde 'Band gap (eV)' değeri en yüksek olan CSD kaydı hangisidir? Değeri ve DOI'yi ver.

**Cevap anahtarı:** `{"csd_refcodes": ["NILCAP"], "dois": ["10.1021/acs.inorgchem.8b01549"], "maximum": 5.263660000000001, "metal": "Tb", "property": "Band gap (eV)"}`

### M030 — filtered_extreme

**Soru:** 'Metal types' alanı tam olarak Gd olan MOF'lar içinde 'Largest included sphere diameter (A)' değeri en yüksek olan CSD kaydı hangisidir? Değeri ve DOI'yi ver.

**Cevap anahtarı:** `{"csd_refcodes": ["TOBKAY"], "dois": ["10.1039/C3CE42553C"], "maximum": 10.72174, "metal": "Gd", "property": "Largest included sphere diameter (A)"}`

### M031 — alias_synthesis_publication

**Soru:** 'UTSA-67' için CSD refcode, metal öncülü, bağlayıcı, çözücü, sıcaklık, reaksiyon süresi ve kaynak DOI nedir?

**Cevap anahtarı:** `{"alias": "UTSA-67", "csd_refcode": "CUVVOG", "doi": "10.1039/C5CC08210B", "linker": "H4L (3,3',5,5'-tetrabromo-benzidine reacted with 4-methoxycarbonylphenylboronic acid)", "metal_precursor": "Zn(NO3)2·6H2O", "reaction_time": "24 hours", "solvent": "DMF–EtOH", "temperature": "80 °C"}`

### M032 — alias_synthesis_publication

**Soru:** 'ZJU-7' için CSD refcode, metal öncülü, bağlayıcı, çözücü, sıcaklık, reaksiyon süresi ve kaynak DOI nedir?

**Cevap anahtarı:** `{"alias": "ZJU-7", "csd_refcode": "BOSHIC", "doi": "10.1039/C4RA07219G", "linker": "H4L [5,5'-(naphthalene-1,4-diyl)diisophthalic acid]", "metal_precursor": "Cu(NO3)2·2.5H2O", "reaction_time": "2 days", "solvent": "DMF (N,N-dimethylformamide), MeCN (acetonitrile), H2O (3:1:1, v/v/v)", "temperature": "80 °C"}`

### M033 — alias_synthesis_publication

**Soru:** 'FJU-12' için CSD refcode, metal öncülü, bağlayıcı, çözücü, sıcaklık, reaksiyon süresi ve kaynak DOI nedir?

**Cevap anahtarı:** `{"alias": "FJU-12", "csd_refcode": "DUPJAB", "doi": "10.1021/acs.cgd.5b00473", "linker": "Trz (1,2,4-triazole), BDC (terephthalic acid)", "metal_precursor": "Cd(NO3)2·4H2O", "reaction_time": "24 h", "solvent": "DMF (N,N-dimethylformamide), distilled water", "temperature": "100 °C"}`

### M034 — alias_synthesis_publication

**Soru:** 'JUC-101' için CSD refcode, metal öncülü, bağlayıcı, çözücü, sıcaklık, reaksiyon süresi ve kaynak DOI nedir?

**Cevap anahtarı:** `{"alias": "JUC-101", "csd_refcode": "RAYMIP", "doi": "10.1039/c2cc32347h", "linker": "TDCPB (1,3,5-tris(3,5-di(4-carboxy-phenyl-1-yl)phenyl-1-yl)benzene)", "metal_precursor": "In3+ ion", "reaction_time": "Not Provided", "solvent": "Not Provided", "temperature": "Not Provided"}`

### M035 — alias_synthesis_publication

**Soru:** 'NJU-Bai16' için CSD refcode, metal öncülü, bağlayıcı, çözücü, sıcaklık, reaksiyon süresi ve kaynak DOI nedir?

**Cevap anahtarı:** `{"alias": "NJU-Bai16", "csd_refcode": "EQETAX", "doi": "10.1039/C5CE00612K", "linker": "HL (3,5-di(pyridin-4-yl) benzoic acid)", "metal_precursor": "Cu(NO3)2·3H2O", "reaction_time": "3 days", "solvent": "N,N′-dimethylformamide (DMF)", "temperature": "70 °C"}`

### M036 — alias_synthesis_publication

**Soru:** '[In(OH)L]' için CSD refcode, metal öncülü, bağlayıcı, çözücü, sıcaklık, reaksiyon süresi ve kaynak DOI nedir?

**Cevap anahtarı:** `{"alias": "[In(OH)L]", "csd_refcode": "CIXDUJ", "doi": "10.1021/cm071079a", "linker": "H2L (4,4′-(hexafluoroisopropylidene)bis(benzoic acid))", "metal_precursor": "In(OAc)3", "reaction_time": "72 h", "solvent": "Distilled water, EtOH (96%)", "temperature": "170 °C"}`

### M037 — alias_synthesis_publication

**Soru:** 'Cu-SIP-3' için CSD refcode, metal öncülü, bağlayıcı, çözücü, sıcaklık, reaksiyon süresi ve kaynak DOI nedir?

**Cevap anahtarı:** `{"alias": "Cu-SIP-3", "csd_refcode": "GIKMOD03", "doi": "10.1021/ja910600b", "linker": "NaH2SIP (5-sulfoisophthalic acid sodium salt)", "metal_precursor": "Cu(NO3)2·H2O", "reaction_time": "5 days", "solvent": "50:50 EtOH−H2O solution", "temperature": "383 K"}`

### M038 — alias_synthesis_publication

**Soru:** 'FIR-12' için CSD refcode, metal öncülü, bağlayıcı, çözücü, sıcaklık, reaksiyon süresi ve kaynak DOI nedir?

**Cevap anahtarı:** `{"alias": "FIR-12", "csd_refcode": "PIQMUZ", "doi": "10.1021/ic4020256", "linker": "H3L (tris((4-carboxyl)phenylduryl)amine)", "metal_precursor": "Ln(NO3)3·6H2O (Ln = Ce)", "reaction_time": "12 hours", "solvent": "DMF/EtOH/H2O (1:1:1, v/v)", "temperature": "100 °C"}`

### M039 — experimental_property_application

**Soru:** 'ZJU-7' için 'Methane Uptake' bulgusunu ve 'Methane Storage' uygulamasının tam durumunu birlikte ver; CSD kodunu ve DOI'yi ekle.

**Cevap anahtarı:** `{"application": "Methane Storage", "condition": "35 bar and 298 K", "csd_refcode": "BOSHIC", "doi": "10.1039/C4RA07219G", "identifier": "ZJU-7", "property": "Methane Uptake", "status": "Recommended", "unit": "cm3(STP) per cm3", "value": "160"}`

### M040 — experimental_property_application

**Soru:** 'JUC-101' için 'CO2 Uptake' bulgusunu ve 'Carbon Capture' uygulamasının tam durumunu birlikte ver; CSD kodunu ve DOI'yi ekle.

**Cevap anahtarı:** `{"application": "Carbon Capture", "condition": "273 K and 1 atm", "csd_refcode": "RAYMIP", "doi": "10.1039/c2cc32347h", "identifier": "JUC-101", "property": "CO2 Uptake", "status": "Investigated", "unit": "cm3 g-1", "value": "44.1"}`

### M041 — experimental_property_application

**Soru:** 'ATAYAX' için 'Thermal Stability' bulgusunu ve 'Carbon Capture' uygulamasının tam durumunu birlikte ver; CSD kodunu ve DOI'yi ekle.

**Cevap anahtarı:** `{"application": "Carbon Capture", "condition": "Observed through variable-temperature PXRD patterns.", "csd_refcode": "ATAYAX", "doi": "10.1021/acs.inorgchem.6b00154", "identifier": "ATAYAX", "property": "Thermal Stability", "status": "Not Recommended", "unit": "°C", "value": "Unstable beyond 50"}`

### M042 — experimental_property_application

**Soru:** '[In(OH)L]' için 'Thermal Stability' bulgusunu ve 'Catalysis' uygulamasının tam durumunu birlikte ver; CSD kodunu ve DOI'yi ekle.

**Cevap anahtarı:** `{"application": "Catalysis", "condition": "none specified", "csd_refcode": "CIXDUJ", "doi": "10.1021/cm071079a", "identifier": "[In(OH)L]", "property": "Thermal Stability", "status": "Recommended", "unit": "°C", "value": "450"}`

### M043 — experimental_property_application

**Soru:** 'AWIBOZ' için 'Pore Volume' bulgusunu ve 'Sensors' uygulamasının tam durumunu birlikte ver; CSD kodunu ve DOI'yi ekle.

**Cevap anahtarı:** `{"application": "Sensors", "condition": "", "csd_refcode": "AWIBOZ", "doi": "10.1021/acs.cgd.6b00593", "identifier": "AWIBOZ", "property": "Pore Volume", "status": "Investigated", "unit": "%", "value": "2.4"}`

### M044 — experimental_property_application

**Soru:** 'FIR-12' için 'Pore Volume' bulgusunu ve 'Hydrogen Storage' uygulamasının tam durumunu birlikte ver; CSD kodunu ve DOI'yi ekle.

**Cevap anahtarı:** `{"application": "Hydrogen Storage", "condition": "Without guest and (Me2NH2)+ cations", "csd_refcode": "PIQMUZ", "doi": "10.1021/ic4020256", "identifier": "FIR-12", "property": "Pore Volume", "status": "Not Recommended", "unit": "%", "value": "22.6"}`

### M045 — experimental_property_application

**Soru:** 'BAVWED' için 'Water Stability' bulgusunu ve 'Photoluminescence' uygulamasının tam durumunu birlikte ver; CSD kodunu ve DOI'yi ekle.

**Cevap anahtarı:** `{"application": "Photoluminescence", "condition": "", "csd_refcode": "BAVWED", "doi": "10.1016/j.molstruc.2017.05.114", "identifier": "BAVWED", "property": "Water Stability", "status": "Investigated", "unit": "", "value": "Stable"}`

## 3. Küresel / Topluluk Düzeyi / Trend

### G001 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'Band gap (eV)' için en yüksek değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["GUTYAW"], "n": 13261, "operation": "maximum", "property": "Band gap (eV)", "value": 6.27072}`

### G002 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'Band gap (eV)' için en düşük değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["ZENBOM"], "n": 13261, "operation": "minimum", "property": "Band gap (eV)", "value": 0.0001309999999999}`

### G003 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'Band gap (eV)' alanının ortalaması nedir? Hesaba giren kayıt sayısını da ver.

**Cevap anahtarı:** `{"n": 13261, "operation": "mean", "property": "Band gap (eV)", "value": 2.171382833722947}`

### G004 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'density [g/cm^3]' için en yüksek değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["IROHAZ"], "n": 8376, "operation": "maximum", "property": "density [g/cm^3]", "value": 4.4706}`

### G005 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'density [g/cm^3]' için en düşük değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["BAZGAM"], "n": 8376, "operation": "minimum", "property": "density [g/cm^3]", "value": 0.126526}`

### G006 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'density [g/cm^3]' alanının ortalaması nedir? Hesaba giren kayıt sayısını da ver.

**Cevap anahtarı:** `{"n": 8376, "operation": "mean", "property": "density [g/cm^3]", "value": 1.3174373031279847}`

### G007 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'CO2 uptake at LP (mol/kg)' için en yüksek değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["LONWIW"], "n": 8376, "operation": "maximum", "property": "CO2 uptake at LP (mol/kg)", "value": 9.3181909364}`

### G008 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'CO2 uptake at LP (mol/kg)' için en düşük değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["WAHMEY01"], "n": 8376, "operation": "minimum", "property": "CO2 uptake at LP (mol/kg)", "value": 2.73379e-05}`

### G009 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'CO2 uptake at LP (mol/kg)' alanının ortalaması nedir? Hesaba giren kayıt sayısını da ver.

**Cevap anahtarı:** `{"n": 8376, "operation": "mean", "property": "CO2 uptake at LP (mol/kg)", "value": 1.8282588423571873}`

### G010 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'CO2 uptake at HP (mol/kg)' için en yüksek değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["MUZKEZ"], "n": 8376, "operation": "maximum", "property": "CO2 uptake at HP (mol/kg)", "value": 33.7667557714}`

### G011 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'CO2 uptake at HP (mol/kg)' için en düşük değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["WAHMEY01"], "n": 8376, "operation": "minimum", "property": "CO2 uptake at HP (mol/kg)", "value": 0.0011891996}`

### G012 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'CO2 uptake at HP (mol/kg)' alanının ortalaması nedir? Hesaba giren kayıt sayısını da ver.

**Cevap anahtarı:** `{"n": 8376, "operation": "mean", "property": "CO2 uptake at HP (mol/kg)", "value": 7.686016792880755}`

### G013 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'CH4 uptake at HP (mol/kg)' için en yüksek değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["BAZGAM"], "n": 8376, "operation": "maximum", "property": "CH4 uptake at HP (mol/kg)", "value": 39.9147146434}`

### G014 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'CH4 uptake at HP (mol/kg)' için en düşük değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["UKULOB"], "n": 8376, "operation": "minimum", "property": "CH4 uptake at HP (mol/kg)", "value": 0.1808325439}`

### G015 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'CH4 uptake at HP (mol/kg)' alanının ortalaması nedir? Hesaba giren kayıt sayısını da ver.

**Cevap anahtarı:** `{"n": 8376, "operation": "mean", "property": "CH4 uptake at HP (mol/kg)", "value": 5.9735700791075335}`

### G016 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'Largest included sphere diameter (A)' için en yüksek değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["BAZGAM"], "n": 20523, "operation": "maximum", "property": "Largest included sphere diameter (A)", "value": 42.79816}`

### G017 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'Largest included sphere diameter (A)' için en düşük değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["ACOCOM", "ACOCUS", "ACODAZ", "AQOLUP", "AQOMEA", "AQOMEA01", "ASINEX", "ASINIB", "BODPAN", "COQLAX", "FOPFAS", "FOSTUE", "ICIKIP", "IMUKUW", "JONKEE", "KUNSUJ", "LELDOX", "NOFQAB", "OLICIX", "OMIMEE", "OMIPEH", "OMITUB", "OPIFUQ", "ORAWAH", "PITPIT", "PURSAY", "PURSIG", "RAHPAT", "RANWAH", "SUVNEE", "TASFAU", "VAHTUW", "VUJBOS", "WIRKOZ", "WUQRAC", "XAVKIR", "XOFGEG", "YOZBAS", "ZUCKIT"], "n": 20523, "operation": "minimum", "property": "Largest included sphere diameter (A)", "value": 0.0}`

### G018 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'Largest included sphere diameter (A)' alanının ortalaması nedir? Hesaba giren kayıt sayısını da ver.

**Cevap anahtarı:** `{"n": 20523, "operation": "mean", "property": "Largest included sphere diameter (A)", "value": 4.483638040734785}`

### G019 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'Total volumetric surface area (m^2/m^3)' için en yüksek değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["MAGNEQ03"], "n": 8376, "operation": "maximum", "property": "Total volumetric surface area (m^2/m^3)", "value": 3272.09}`

### G020 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'Total volumetric surface area (m^2/m^3)' için en düşük değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["YAPYUK"], "n": 8376, "operation": "minimum", "property": "Total volumetric surface area (m^2/m^3)", "value": 1.0702}`

### G021 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'Total volumetric surface area (m^2/m^3)' alanının ortalaması nedir? Hesaba giren kayıt sayısını da ver.

**Cevap anahtarı:** `{"n": 8376, "operation": "mean", "property": "Total volumetric surface area (m^2/m^3)", "value": 1016.0688474541179}`

### G022 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'total_SA_gravimetric' için en yüksek değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["QIYDIN"], "n": 8376, "operation": "maximum", "property": "total_SA_gravimetric", "value": 6792.145433938972}`

### G023 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'total_SA_gravimetric' için en düşük değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["QADVUN"], "n": 8376, "operation": "minimum", "property": "total_SA_gravimetric", "value": 0.5380078120135652}`

### G024 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'total_SA_gravimetric' alanının ortalaması nedir? Hesaba giren kayıt sayısını da ver.

**Cevap anahtarı:** `{"n": 8376, "operation": "mean", "property": "total_SA_gravimetric", "value": 1057.2186275933238}`

### G025 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'pure_CO2_kH' için en yüksek değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["DIVNIH"], "n": 8376, "operation": "maximum", "property": "pure_CO2_kH", "value": 0.96287}`

### G026 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'pure_CO2_kH' için en düşük değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["WAHMEY01"], "n": 8376, "operation": "minimum", "property": "pure_CO2_kH", "value": 9.96489e-10}`

### G027 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'pure_CO2_kH' alanının ortalaması nedir? Hesaba giren kayıt sayısını da ver.

**Cevap anahtarı:** `{"n": 8376, "operation": "mean", "property": "pure_CO2_kH", "value": 0.012673777003288969}`

### G028 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'pure_methane_kH' için en yüksek değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["MISQIQ"], "n": 8376, "operation": "maximum", "property": "pure_methane_kH", "value": 0.00427099}`

### G029 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'pure_methane_kH' için en düşük değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver.

**Cevap anahtarı:** `{"csd_refcodes": ["UKULOB"], "n": 8376, "operation": "minimum", "property": "pure_methane_kH", "value": 3.44319e-08}`

### G030 — numeric_aggregate

**Soru:** Tüm veri kümesinde 'pure_methane_kH' alanının ortalaması nedir? Hesaba giren kayıt sayısını da ver.

**Cevap anahtarı:** `{"n": 8376, "operation": "mean", "property": "pure_methane_kH", "value": 2.971116163400191e-05}`

### G031 — canonical_mof_count

**Soru:** Birleştirilmiş açık veri kümesinde kaç kanonik CSD/MOF kaydı vardır?

**Cevap anahtarı:** `{"canonical_mofs": 20523}`

### G032 — computational_profile_count

**Soru:** Kaç MOF için hesaplamalı özellik profili bulunmaktadır?

**Cevap anahtarı:** `{"computational_profiles": 20523}`

### G033 — descriptor_profile_count

**Soru:** Kaç MOF için geometrik/RAC tanımlayıcı profili bulunmaktadır?

**Cevap anahtarı:** `{"descriptor_profiles": 14277}`

### G034 — alias_relation_count

**Soru:** Veri kümesinde kaç benzersiz alias-CSD eşleştirme ilişkisi vardır?

**Cevap anahtarı:** `{"alias_csd_relations": 30636}`

### G035 — water_distribution

**Soru:** Su kararlılığı gözlemlerinin Stable/Unstable dağılımı ve toplamı nedir?

**Cevap anahtarı:** `{"Stable": 1195, "Unstable": 608, "total": 1803}`

### G036 — publication_count

**Soru:** Birleştirilmiş veri kümesinde DOI ile temsil edilen kaç benzersiz yayın vardır?

**Cevap anahtarı:** `{"publications": 12406}`

### G037 — rich_demo_count

**Soru:** Deneysel özellik, uygulama ve sentez metni içeren zengin açık demo kaç MOF kaydı barındırır?

**Cevap anahtarı:** `{"rich_demo_records": 100}`

### G038 — top_metal_types

**Soru:** 'Metal types' alanında en sık görülen ilk üç değer ve kayıt sayıları nelerdir?

**Cevap anahtarı:** `{"top_3": [{"count": 3634, "metal": "Zn"}, {"count": 2845, "metal": "Cu"}, {"count": 2786, "metal": "Cd"}]}`

### G039 — top_crystal_systems

**Soru:** Veri kümesindeki en yaygın üç kristal sistemi ve kayıt sayıları nelerdir?

**Cevap anahtarı:** `{"top_3": [{"count": 8309, "crystal_system": "monoclinic"}, {"count": 6880, "crystal_system": "triclinic"}, {"count": 2502, "crystal_system": "orthorhombic"}]}`

### G040 — top_journals

**Soru:** Hesaplamalı tabloda en çok MOF kaydıyla ilişkilendirilen ilk üç dergi ve sayıları nelerdir?

**Cevap anahtarı:** `{"top_3": [{"count": 2031, "journal": "Journal(CrystEngComm)"}, {"count": 1962, "journal": "Journal(Crystal Growth and Design)"}, {"count": 1774, "journal": "Journal(Inorganic Chemistry)"}]}`

### G041 — crystal_system_highest_mean_density

**Soru:** En az 50 yoğunluk kaydı olan kristal sistemleri arasında ortalama 'density [g/cm^3]' değeri en yüksek olan hangisidir? Ortalama ve n değerini ver.

**Cevap anahtarı:** `{"crystal_system": "triclinic", "mean_density": 1.4260275233870967, "n": 1240}`

### G042 — common_metal_highest_mean_bandgap

**Soru:** En sık görülen 10 'Metal types' değeri içinde ortalama bant aralığı en yüksek grup hangisidir? Ortalama 'Band gap (eV)' ve n değerini ver.

**Cevap anahtarı:** `{"mean_band_gap_eV": 2.9758332139037433, "metal": "Tb", "n": 187}`

### G043 — bandgap_coverage

**Soru:** Hesaplamalı MOF kayıtlarının yüzde kaçında 'Band gap (eV)' değeri bulunmaktadır? Pay, payda ve yüzdeyi ver.

**Cevap anahtarı:** `{"percentage": 64.61530965258491, "total": 20523, "with_band_gap": 13261}`

### G044 — stable_water_percentage

**Soru:** Su kararlılığı gözlemlerinin yüzde kaçı Stable etiketlidir? Pay, payda ve yüzdeyi ver.

**Cevap anahtarı:** `{"percentage": 66.27842484747643, "stable": 1195, "total": 1803}`

### G045 — sphere_co2_correlation

**Soru:** 'Largest included sphere diameter (A)' ile 'CO2 uptake at LP (mol/kg)' arasındaki Pearson korelasyonunun yönü ve katsayısı nedir? n değerini ver.

**Cevap anahtarı:** `{"direction": "negative", "n": 8376, "pearson_r": -0.18118567075434644}`

## 4. Bulanık / Anlamsal / Serbest Metin

### S001 — application_property

**Soru:** Açık metal merkezleri, uygun gözenekleri ve kalıcı porozitesi sayesinde 35 bar ve 298 K'de yüksek CH4 depoladığı anlatılan yapı hangisidir? CSD kodunu, metan alımını ve uygulama durumunu ver.

**Cevap anahtarı:** `{"application": "Methane Storage", "application_status": "Recommended", "csd_refcode": "BOSHIC", "property": "Methane Uptake", "property_condition": "35 bar and 298 K", "property_unit": "cm3(STP) per cm3", "property_value": "160"}`

### S002 — application_property

**Soru:** BET alanı çok yüksek olan ve 30 atm/77 K'de H2 adsorpsiyonu nedeniyle gaz depolama için önerilen yapı hangisidir? CSD kodunu, CO2 alımını ve hidrojen depolama durumunu ver.

**Cevap anahtarı:** `{"application": "Hydrogen Storage", "application_status": "Recommended", "csd_refcode": "RAYMIP", "property": "CO2 Uptake", "property_condition": "273 K and 1 atm", "property_unit": "cm3 g-1", "property_value": "44.1"}`

### S003 — application_property

**Soru:** Suda ve organik çözücülerde kararlı kalıp süzme ile geri kazanılabilen ve tekrar kullanılabilen Lewis asit katalizörü hangi MOF'tur? Su kararlılığı ve kataliz durumunu ver.

**Cevap anahtarı:** `{"application": "Catalysis", "application_status": "Recommended", "csd_refcode": "CIXDUJ", "property": "Water Stability", "property_condition": "", "property_unit": "", "property_value": "Stable"}`

### S004 — all_applications

**Soru:** Nitrobenzaldehit ile lüminesans söndürme ve Henry reaksiyonlarında heterojen asimetrik kataliz davranışı anlatılan CSD kaydı hangisidir? Kayıtlı tüm uygulama-durum çiftlerini ver.

**Cevap anahtarı:** `{"applications": [{"application": "Optical Devices", "status": "Investigated"}, {"application": "Sensors", "status": "Investigated"}, {"application": "Catalysis", "status": "Recommended"}], "csd_refcode": "AWIBOZ"}`

### S005 — application_property

**Soru:** Çözücü uzaklaştırıldığında ısıtmayla çerçevesi kararsızlaşan ve açık gözenekli gaz depolama yapısı elde edilemeyen MOF hangisidir? Termal bulguyu ve karbon yakalama durumunu ver.

**Cevap anahtarı:** `{"application": "Carbon Capture", "application_status": "Not Recommended", "csd_refcode": "ATAYAX", "property": "Thermal Stability", "property_condition": "Observed through variable-temperature PXRD patterns.", "property_unit": "°C", "property_value": "Unstable beyond 50"}`

### S006 — water_evidence

**Soru:** Suda ve yaygın organik çözücülerde çözünmediği bildirilen (3,4,4)-bağlantılı 3B ağın CSD kodu ve su kararlılığı etiketi nedir?

**Cevap anahtarı:** `{"csd_refcode": "AHOBEG", "property": "Water Stability", "property_value": "Stable"}`

### S007 — water_evidence

**Soru:** Nemli atmosfere çıkar çıkmaz tek kristalliğini kaybeden ve hidratlanınca yapısal yeniden düzenlenme gösteren MOF'un CSD kodu ve su kararlılığı etiketi nedir?

**Cevap anahtarı:** `{"csd_refcode": "WAJHOG", "property": "Water Stability", "property_value": "Unstable"}`

### S008 — two_properties

**Soru:** Havada kararlı, suda ve yaygın organik çözücülerde çözünmeyen; TGA'da 320 °C'ye kadar dayanan yapı hangisidir? CSD kodunu ve iki kararlılık bulgusunu ver.

**Cevap anahtarı:** `{"condition_1": "", "condition_2": "Thermal gravimetric analysis (TGA) was used.", "csd_refcode": "NUKNEN", "property_1": "Water Stability", "property_2": "Thermal Stability", "unit_1": "Not applicable", "unit_2": "°C", "value_1": "Stable", "value_2": "320"}`

### S009 — two_properties

**Soru:** Suda yapılan testte değiştiği, çevrim kabiliyetinin zayıf olduğu ve yaklaşık 200 °C'ye kadar kristalliğini koruduğu belirtilen yapı hangisidir? CSD kodunu ve iki kararlılık bulgusunu ver.

**Cevap anahtarı:** `{"condition_1": "", "condition_2": "", "csd_refcode": "ABAYIO", "property_1": "Water Stability", "property_2": "Thermal Stability", "unit_1": "", "unit_2": "°C", "value_1": "Unstable", "value_2": "200"}`

### S010 — application_property

**Soru:** Isıl kararlılığı ve suda/organik çözücülerde çözünmemesi nedeniyle fotolüminesans malzemesi adayı olarak incelenen yapı hangisidir? Su kararlılığı ile uygulama durumunu ver.

**Cevap anahtarı:** `{"application": "Photoluminescence", "application_status": "Investigated", "csd_refcode": "BAVWED", "property": "Water Stability", "property_condition": "", "property_unit": "", "property_value": "Stable"}`

### S011 — application_property

**Soru:** Küçük gözenekleri nedeniyle N2 ve H2'yi neredeyse hiç adsorplayamadığı belirtilen FIR yapısı hangisidir? Gözenek hacmini ve hidrojen depolama durumunu ver.

**Cevap anahtarı:** `{"application": "Hydrogen Storage", "application_status": "Not Recommended", "csd_refcode": "PIQMUZ", "property": "Pore Volume", "property_condition": "Without guest and (Me2NH2)+ cations", "property_unit": "%", "property_value": "22.6"}`

### S012 — application_only

**Soru:** Uyarılmış enerjinin Gd(III)'e aktarılamaması nedeniyle yalnız Zn-bağlayıcı kaynaklı geniş emisyon veren polimerin CSD kodu ve fotolüminesans durumu nedir?

**Cevap anahtarı:** `{"application": "Photoluminescence", "application_status": "Not Recommended", "csd_refcode": "NEYVAR"}`

### S013 — application_only

**Soru:** Cu(I)-olefin komplekslerinin floresan sensör ve olefin ayırma kullanımından söz edilen kayıt hangisidir? CSD kodunu ve sensör uygulama durumunu ver.

**Cevap anahtarı:** `{"application": "Sensors", "application_status": "Investigated", "csd_refcode": "DEPVUQ"}`

### S014 — application_only

**Soru:** Bakır merkezleri arasında baskın antiferromanyetik etkileşimler ölçülen bileşiğin CSD kodu ve manyetik malzeme durumu nedir?

**Cevap anahtarı:** `{"application": "Magnetic Material", "application_status": "Investigated", "csd_refcode": "GELPUJ"}`

### S015 — application_property

**Soru:** Metal merkezleri arasında güçlü antiferromanyetik değişim gösteren ve 3B binodal ağ olarak tanımlanan yapı hangisidir? Topolojisini ve manyetik malzeme durumunu ver.

**Cevap anahtarı:** `{"application": "Magnetic Material", "application_status": "Investigated", "csd_refcode": "TIDVUZ", "property": "Topology", "property_condition": "", "property_unit": "", "property_value": "3D binodal network with the point symbol of (63) (67.83)"}`

### S016 — application_only

**Soru:** Atık PET şişeden gelen bağlayıcıyla hazırlanıp metal aktivatörü olmadan beyaz/sarı-turuncu emisyon veren yapı hangisidir? CSD kodunu ve fotolüminesans durumunu ver.

**Cevap anahtarı:** `{"application": "Photoluminescence", "application_status": "Recommended", "csd_refcode": "ESIGES02"}`

### S017 — two_properties

**Soru:** 273 K ve 1 bar koşulunda hem yüksek CO2 seçiciliği hem de 50.3 cm3 g−1 CH4 alımı bildirilen NJU yapısı hangisidir? CSD kodunu ve iki alım değerini ver.

**Cevap anahtarı:** `{"condition_1": "1 bar and 273 K", "condition_2": "1 bar and 273 K", "csd_refcode": "EQETAX", "property_1": "CO2 Uptake", "property_2": "Methane Uptake", "unit_1": "wt%", "unit_2": "cm3 g−1", "value_1": "22.4", "value_2": "50.3"}`

### S018 — two_properties

**Soru:** Aynı adsorpsiyon analizinde 1137 m2 g−1 BET alanı ve 0.47 cm3 g−1 gözenek hacmi verilen UTSA yapısı hangisidir? CSD kodunu ve iki değeri ver.

**Cevap anahtarı:** `{"condition_1": "Not specified", "condition_2": "Not specified", "csd_refcode": "CUVVOG", "property_1": "BET Surface Area", "property_2": "Pore Volume", "unit_1": "m2 g-1", "unit_2": "cm3 g-1", "value_1": "1137", "value_2": "0.47"}`

### S019 — two_properties

**Soru:** Tam desolvasyon sonrası %54.9 serbest hacme sahip olup 196 K'de CO2 adsorpsiyonundan BET alanı hesaplanan FJU yapısı hangisidir? İki gözeneklilik değerini ver.

**Cevap anahtarı:** `{"condition_1": "Fully desolvated structure", "condition_2": "CO₂ adsorption at 196 K", "csd_refcode": "DUPJAB", "property_1": "Pore Volume", "property_2": "BET Surface Area", "unit_1": "%", "unit_2": "m²/g", "value_1": "54.9", "value_2": "136.2"}`

### S020 — two_properties

**Soru:** Suda/organik çözücülerde çözünmeyen ve termogravimetrik analizde çok aşamalı kütle kaybı gösteren Eu yapısı hangisidir? Su ve termal kararlılık bulgularını ver.

**Cevap anahtarı:** `{"condition_1": "", "condition_2": "Thermogravimetric analysis", "csd_refcode": "SARMOO", "property_1": "Water Stability", "property_2": "Thermal Stability", "unit_1": "", "unit_2": "%, °C", "value_1": "Stable", "value_2": "First weight loss of 11.5% from 145 to 274 °C, framework begins to decompose at 355 °C and ends at 641 °C with 29.2% residue"}`

### S021 — application_only

**Soru:** Sm, Eu, Tb ve Dy merkezli lüminesans şiddeti Tb > Eu > Dy > Sm sırasını veren lantanit kompleksinin CSD kodu ve sensör durumu nedir?

**Cevap anahtarı:** `{"application": "Sensors", "application_status": "Investigated", "csd_refcode": "GIGBII"}`

### S022 — two_properties

**Soru:** Cd merkezlerinin 5-bağlantılı düğüm kabul edildiği 3,5L2 topolojili ve yalnız 47 °C'ye kadar kararlı yapı hangisidir? CSD kodunu, topoloji ve termal kararlılık değerini ver.

**Cevap anahtarı:** `{"condition_1": "Not specified", "condition_2": "Heated up in nitrogen gas at a pressure of 1 atm with a heating rate of 10°Cmin−1.", "csd_refcode": "CAZXEJ", "property_1": "Topology", "property_2": "Thermal Stability", "unit_1": "", "unit_2": "°C", "value_1": "3,5L2", "value_2": "47"}`

