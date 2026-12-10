# 01 - Vectorization & Linear Prediction

## Bu Matematik ML'de Ne İşe Yarar?
Makine öğrenmesi modelleri veri tablolarını satır satır döngülerle değil, sayısal matrisler ve vektörler olarak işler. Doğrusal regresyonda tüm veri seti için tahmin üretmek $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ matris çarpımına dayanır.

## Bu Modülde Neler Uygulandı?
- **Boyut (Shape) Kontrolü:** `(m, n)` boyutundaki özellik matrisi ile `(n,)` boyutundaki ağırlık vektörünün `@` operatörüyle çarpımı.
- **Broadcasting:** Skaler sabit terimin ($b$) sonuç vektörünün tüm elemanlarına döngüsüz eklenmesi.
- **Hız Benchmark'ı:** 1.000.000 satırlık veri setinde saf Python `for` döngüsü ile NumPy vektörleştirmesinin süre karşılaştırması.