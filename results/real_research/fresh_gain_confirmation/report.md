# Yeni kör band aralığı doğrulaması

Yalnız kilitlenmiş tahminlerden ve doğrulanmış resmî hedeflerden üretilmiştir.

N=1200; bileşim kümesi=1171. Birincil başarı koşulu: **sağlandı**.

| Yöntem | MAE (eV) | RMSE | R² | MedAE |
|---|---:|---:|---:|---:|
| llmprop | 1.389861 | 2.212815 | -0.510184 | 0.566226 |
| vector | 0.752599 | 1.196332 | 0.558589 | 0.454653 |
| hybrid | 0.695599 | 1.143224 | 0.596910 | 0.401766 |
| graph | 0.846149 | 1.317102 | 0.464970 | 0.553337 |
| hyde | 0.792133 | 1.253498 | 0.515396 | 0.459651 |
| structured | 0.981194 | 1.527618 | 0.280271 | 0.583664 |
| pooled_row_static | 0.704196 | 1.131962 | 0.604812 | 0.424590 |
| pooled_group_static | 0.698033 | 1.129138 | 0.606782 | 0.407353 |
| aflow_row_static | 0.696907 | 1.132743 | 0.604267 | 0.398676 |
| aflow_group_static | 0.696907 | 1.132743 | 0.604267 | 0.398676 |
| equal_mean | 0.837602 | 1.301069 | 0.477916 | 0.449522 |
| candidate | 0.665488 | 1.097350 | 0.628610 | 0.397196 |
| linear_dynamic_control | 0.667757 | 1.123029 | 0.611025 | 0.354844 |
| constant_gate_control | 0.804505 | 1.272755 | 0.500392 | 0.465364 |

| Birincil kontrol | MAE kazanımı [CI %95] | Düzeltilmiş alt sınır | Holm p |
|---|---|---:|---:|
| llmprop | 0.724372 [0.645329, 0.801919] | 0.621335 | 0.001100 |
| vector | 0.087110 [0.061119, 0.113915] | 0.053064 | 0.001100 |
| hybrid | 0.030111 [0.016436, 0.044052] | 0.012336 | 0.001100 |
| graph | 0.180660 [0.141190, 0.219570] | 0.129543 | 0.001100 |
| hyde | 0.126645 [0.092734, 0.159953] | 0.081276 | 0.001100 |
| structured | 0.315706 [0.268244, 0.363139] | 0.252776 | 0.001100 |
| pooled_row_static | 0.038708 [0.027224, 0.050132] | 0.023336 | 0.001100 |
| pooled_group_static | 0.032544 [0.021094, 0.044115] | 0.017397 | 0.001100 |
| aflow_row_static | 0.031418 [0.018118, 0.045068] | 0.013565 | 0.001100 |
| aflow_group_static | 0.031418 [0.018118, 0.045068] | 0.013565 | 0.001100 |
| equal_mean | 0.172114 [0.142693, 0.201008] | 0.133915 | 0.001100 |

Pozitif kazanç dondurulmuş aday lehinedir. Başarı koşulu bütün 11 kontrolü birlikte kapsar. Diğer dinamik aday ve sabit ortalama ağırlık kontrolü ikincildir; sonuçtan sonra kazanan seçilmez.

Bu test yalnız band aralığını kapsar. Formül-görülmüş yarı tamamen yeni kimya değildir. Yapı yeniliği taranan referanslarla sınırlıdır. AFLOW ve eğitim kaynaklarının DFT protokolleri farklı olabilir. Bu kohort yeni mekanizma geliştirmede kullanılırsa yeniden kör test sayılamaz.
