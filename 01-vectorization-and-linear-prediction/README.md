# 01 - Vectorization & Linear Prediction

Lineer cebir çalışırken matris çarpımının kod tarafında ne kadar fark yarattığını görmek için yazdığım ilk deneme. Doğrusal regresyondaki $\hat{y} = Xw + b$ hesabını önce klasik Python `for` döngüsüyle, sonra NumPy (`@`) ile yazıp karşılaştırdım.

## Ne yaptım?
- Küçük bir 3 evlik veri setinde `(3, 2) @ (2,)` boyut kontrolünü ve `b` sabitinin broadcasting ile eklenmesini doğruladım.
- Hata hesabını (MSE) döngü kurmadan doğrudan iç çarpım (`diff @ diff`) ile hesapladım.
- 1 milyon satır ve 10 özellikli rastgele bir matriste hız testi çalıştırdım.

## Kendi bilgisayarımdaki test sonucu
- Saf Python döngüsü: `0.4077 sn`
- NumPy (`@`): `0.0088 sn`
- Yaklaşık **46.1x** hız farkı çıktı.

## Çalıştırmak için
```bash
python linear_prediction.py
