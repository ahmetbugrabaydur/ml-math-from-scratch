import time
import numpy as np


def predict_loop(X: list[list[float]], w: list[float], b: float) -> list[float]:
    """Saf Python döngüleri ile doğrusal tahmin (y_hat = Xw + b)."""
    predictions = []
    for row in X:
        dot_val = 0.0
        for x_j, w_j in zip(row, w):
            dot_val += x_j * w_j
        predictions.append(dot_val + b)
    return predictions


def predict_vectorized(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """NumPy matris çarpımı (@) ve broadcasting ile doğrusal tahmin."""
    # Boyut uyumluluğu kontrolü: (m, n) @ (n,) -> (m,)
    assert X.ndim == 2, "X 2 boyutlu bir matris olmalı."
    assert X.shape[1] == w.shape[0], f"Boyut uyuşmazlığı: {X.shape[1]} != {w.shape[0]}"
    return X @ w + b


def run_house_price_example() -> None:
    """Not defterindeki 3 evlik örnek üzerinden doğrulama."""
    # X: [m^2 alanı, oda sayısı] -> (3, 2)
    X = np.array([
        [80, 2],
        [120, 3],
        [95, 2],
    ], dtype=float)
    w = np.array([1.5, 10.0])  # (2,)
    b = 10.0
    y_true = np.array([150.0, 220.0, 175.0])

    y_pred = predict_vectorized(X, w, b)
    print("--- 1. Ev Fiyatı Matris Çarpımı Doğrulaması ---")
    print(f"X shape: {X.shape}, w shape: {w.shape} -> y_pred shape: {y_pred.shape}")
    print(f"Tahminler : {y_pred}")
    print(f"Gerçekler : {y_true}")

    # TODO (Senin Görevin): Döngü kullanmadan sadece NumPy ile Ortalama Kare Hatayı (MSE) hesapla.
    # İpucu: Hata vektörü diff = y_true - y_pred ise, kareler toplamı (diff @ diff) olur.
    mse = None  # <-- Burayı doldur
    print(f"MSE Hatası: {mse}\n")


def run_benchmark(num_samples: int = 1_000_000, num_features: int = 10) -> None:
    """1 milyon satırda Python döngüsü vs. NumPy vektörleştirme hız kıyaslaması."""
    rng = np.random.default_rng(seed=42)
    X_np = rng.normal(size=(num_samples, num_features))
    w_np = rng.normal(size=(num_features,))
    b = 5.0

    # Saf Python testi için listeye çevir
    X_list = X_np.tolist()
    w_list = w_np.tolist()

    start_loop = time.perf_counter()
    pred_list = predict_loop(X_list, w_list, b)
    loop_duration = time.perf_counter() - start_loop

    start_vec = time.perf_counter()
    pred_np = predict_vectorized(X_np, w_np, b)
    vec_duration = time.perf_counter() - start_vec

    # İki yöntemin aynı sonucu ürettiğini doğrula
    assert np.allclose(pred_list, pred_np), "Sonuçlar eşleşmiyor!"

    speedup = loop_duration / vec_duration
    print(f"--- 2. Vektörleştirme Hız Testi ({num_samples:,} satır, {num_features} özellik) ---")
    print(f"Saf Python Döngüsü : {loop_duration:.4f} saniye")
    print(f"NumPy (@) Çarpımı  : {vec_duration:.4f} saniye")
    print(f"Hız Farkı          : NumPy yaklaşık {speedup:.1f}x daha hızlı çalıştı.")


if __name__ == "__main__":
    run_house_price_example()
    run_benchmark()
