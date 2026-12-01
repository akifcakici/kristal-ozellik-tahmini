# Reconstructed adapter boundary

Bu klasördeki örnekler sentetiktir. Resmi LLM-Prop kaynağı veya ağırlıkları
indirilmiş değildir. Yerel sarmalayıcı: `textedge_router.llmprop_inference`.

`--backend mock` yalnız test/simülasyon içindir. Gerçek model,
`--backend adapter --adapter package:function --checkpoint PATH` ile açıkça
bağlanır. Adapter, `(rows, property_name, checkpoint)` alır ve girdiyle aynı
sırada sayısal tahmin döndürür. Model girdilerinden hedef sütunları çıkarılır.
Checkpoint eksikliğinde otomatik mock dönüşü yapılmaz.
