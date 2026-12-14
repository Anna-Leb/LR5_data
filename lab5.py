"""
ЛР 5. Преобразование Фурье, частотная область и фильтрация.
Запуск:
    python main.py image.png sound.mp3
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import librosa
import soundfile as sf

RESULTS_DIR = "results5"
os.makedirs(RESULTS_DIR, exist_ok=True)

#  ИЗОБРАЖЕНИЕ
def load_image(path):
    """Читаем картинку и переводим в оттенки серого (массив чисел)."""
    img = Image.open(path).convert("L")
    return np.array(img, dtype=float)

def make_distance_map(shape):
    """
    Для каждого пикселя считаем расстояние до центра спектра.
    Центр = нулевая частота. Чем дальше от центра, тем выше частота.
    """
    rows, cols = shape
    y, x = np.ogrid[:rows, :cols]
    return np.sqrt((y - rows / 2) ** 2 + (x - cols / 2) ** 2)

# --- Маски фильтров: 1 = частота пропускается, 0 = частота вырезается ---
def mask_lowpass(shape, r):
    """Фильтр нижних частот: оставляем всё, что ближе r к центру."""
    return (make_distance_map(shape) <= r).astype(float)

def mask_highpass(shape, r):
    """Фильтр верхних частот: оставляем всё, что дальше r от центра."""
    return (make_distance_map(shape) > r).astype(float)

def mask_bandpass(shape, r1, r2):
    """Полосовой фильтр: оставляем только кольцо между r1 и r2."""
    d = make_distance_map(shape)
    return ((d >= r1) & (d <= r2)).astype(float)

def mask_bandstop(shape, r1, r2):
    """Режекторный фильтр: вырезаем кольцо между r1 и r2."""
    return 1.0 - mask_bandpass(shape, r1, r2)

def apply_filter_image(spectrum, mask):
    """Умножаем спектр на маску и делаем обратное преобразование."""
    filtered_spectrum = spectrum * mask
    # ifftshift возвращает центр спектра обратно в угол, ifft2 - обратное FFT
    result = np.fft.ifft2(np.fft.ifftshift(filtered_spectrum))
    return filtered_spectrum, np.abs(result)


def process_image(path):
    img = load_image(path)
    shape = img.shape
    print(f"Изображение: {shape[1]}x{shape[0]} пикселей")

    # 2D FFT; fftshift переносит нулевую частоту в центр картинки
    spectrum = np.fft.fftshift(np.fft.fft2(img))
    amplitude = np.abs(spectrum)            # амплитудный спектр
    log_spectrum = np.log1p(amplitude)      # логарифмический спектр (log(1+A))

    # --- 1. Исходное изображение и его спектры ---
    fig, ax = plt.subplots(1, 3, figsize=(14, 5))
    ax[0].imshow(img, cmap="gray");           ax[0].set_title("Исходное изображение")
    ax[1].imshow(amplitude, cmap="gray");     ax[1].set_title("Амплитудный спектр")
    ax[2].imshow(log_spectrum, cmap="gray");  ax[2].set_title("Лог-спектр log(1+A)")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "image_00_spectrum.png"), dpi=120)
    plt.close()

    # --- 2. Фильтры. Для каждого пробуем несколько наборов параметров ---
    # Радиусы указаны в пикселях спектра (от центра)
    filters = [
        ("Фильтр нижних частот (ФНЧ)", "lowpass",
         mask_lowpass, [(10,), (30,), (80,)]),
        ("Фильтр верхних частот (ФВЧ)", "highpass",
         mask_highpass, [(5,), (20,), (60,)]),
        ("Полосовой фильтр", "bandpass",
         mask_bandpass, [(10, 30), (30, 80), (80, 150)]),
        ("Режекторный фильтр", "bandstop",
         mask_bandstop, [(10, 30), (30, 80), (80, 150)]),
    ]

    for number, (title, name, mask_func, params_list) in enumerate(filters, start=1):
        n = len(params_list)
        # 4 строки: маска, спектр после фильтра, результат; + исходник в 1-м столбце
        fig, axes = plt.subplots(3, n + 1, figsize=(4 * (n + 1), 11))
        fig.suptitle(title, fontsize=16)

        # Первый столбец - исходные данные для сравнения
        axes[0, 0].imshow(log_spectrum, cmap="gray")
        axes[0, 0].set_title("Исходный лог-спектр")
        axes[1, 0].imshow(log_spectrum, cmap="gray")
        axes[1, 0].set_title("Исходный лог-спектр")
        axes[2, 0].imshow(img, cmap="gray")
        axes[2, 0].set_title("Исходное изображение")

        for i, params in enumerate(params_list, start=1):
            mask = mask_func(shape, *params)
            filtered_spectrum, result = apply_filter_image(spectrum, mask)

            axes[0, i].imshow(mask, cmap="gray")
            axes[0, i].set_title(f"Маска, параметры = {params}")
            axes[1, i].imshow(np.log1p(np.abs(filtered_spectrum)), cmap="gray")
            axes[1, i].set_title("Спектр после фильтра")
            axes[2, i].imshow(result, cmap="gray")
            axes[2, i].set_title("Результат (обратное FFT)")

        for a in axes.ravel():
            a.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, f"image_{number:02d}_{name}.png"), dpi=120)
        plt.close()

#  ЗВУК
def fft_filter(signal, sr, kind, f1, f2=None):
    """
    Фильтрация звука в частотной области.
    kind: 'lowpass' | 'highpass' | 'bandpass' | 'bandstop'
    f1, f2 - границы в Гц.
    """
    spectrum = np.fft.rfft(signal)                          # FFT (только положительные частоты)
    freqs = np.fft.rfftfreq(len(signal), d=1 / sr)          # частота (Гц) для каждого элемента

    if kind == "lowpass":
        mask = freqs <= f1                                  # оставляем частоты ниже f1
    elif kind == "highpass":
        mask = freqs >= f1                                  # оставляем частоты выше f1
    elif kind == "bandpass":
        mask = (freqs >= f1) & (freqs <= f2)                # оставляем полосу f1..f2
    elif kind == "bandstop":
        mask = ~((freqs >= f1) & (freqs <= f2))             # вырезаем полосу f1..f2
    else:
        raise ValueError("Неизвестный тип фильтра")

    filtered = np.fft.irfft(spectrum * mask, n=len(signal))  # обратное FFT
    return filtered


def plot_sound_comparison(original, filtered, sr, title, filename):
    """Рисуем сравнение: волна, спектр мощности, спектрограмма (до и после)."""
    t = np.arange(len(original)) / sr
    freqs = np.fft.rfftfreq(len(original), d=1 / sr)

    # Спектр мощности = квадрат модуля FFT. Берём в дБ, чтобы было видно слабые частоты
    power_orig = np.abs(np.fft.rfft(original)) ** 2
    power_filt = np.abs(np.fft.rfft(filtered)) ** 2
    db_orig = 10 * np.log10(power_orig + 1e-12)
    db_filt = 10 * np.log10(power_filt + 1e-12)

    fig, ax = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle(title, fontsize=15)

    # Строка 1: временная форма
    ax[0, 0].plot(t, original, linewidth=0.5)
    ax[0, 0].set_title("Волновая форма: до")
    ax[0, 1].plot(t, filtered, linewidth=0.5)
    ax[0, 1].set_title("Волновая форма: после")
    for a in ax[0]:
        a.set_xlabel("Время, с")
        a.set_ylabel("Амплитуда")
        a.set_ylim(-1.05 * np.max(np.abs(original)), 1.05 * np.max(np.abs(original)))

    # Строка 2: спектр мощности
    ax[1, 0].plot(freqs, db_orig, linewidth=0.5)
    ax[1, 0].set_title("Спектр мощности: до")
    ax[1, 1].plot(freqs, db_filt, linewidth=0.5)
    ax[1, 1].set_title("Спектр мощности: после")
    for a in ax[1]:
        a.set_xlabel("Частота, Гц")
        a.set_ylabel("Мощность, дБ")
        a.set_ylim(db_orig.min(), db_orig.max() + 5)   # одинаковая шкала для сравнения

    # Строка 3: спектрограммы
    ax[2, 0].specgram(original, Fs=sr, NFFT=1024, noverlap=512, cmap="magma")
    ax[2, 0].set_title("Спектрограмма: до")
    ax[2, 1].specgram(filtered, Fs=sr, NFFT=1024, noverlap=512, cmap="magma")
    ax[2, 1].set_title("Спектрограмма: после")
    for a in ax[2]:
        a.set_xlabel("Время, с")
        a.set_ylabel("Частота, Гц")

    plt.tight_layout()
    plt.savefig(filename, dpi=110)
    plt.close()

def process_sound(path):
    # mono=True - делаем один канал, sr=None - сохраняем исходную частоту дискретизации
    signal, sr = librosa.load(path, sr=None, mono=True)
    print(f"Звук: {len(signal) / sr:.1f} с, частота дискретизации {sr} Гц")

    # --- 1. Исходный сигнал: волна, FFT, спектр мощности, спектрограмма ---
    t = np.arange(len(signal)) / sr
    freqs = np.fft.rfftfreq(len(signal), d=1 / sr)
    fft_abs = np.abs(np.fft.rfft(signal))                   # амплитудный спектр (FFT)
    power_db = 10 * np.log10(fft_abs ** 2 + 1e-12)          # спектр мощности в дБ

    fig, ax = plt.subplots(2, 2, figsize=(14, 8))
    ax[0, 0].plot(t, signal, linewidth=0.5)
    ax[0, 0].set_title("Волновая форма")
    ax[0, 0].set_xlabel("Время, с")
    ax[0, 1].plot(freqs, fft_abs, linewidth=0.5)
    ax[0, 1].set_title("FFT (амплитудный спектр)")
    ax[0, 1].set_xlabel("Частота, Гц")
    ax[1, 0].plot(freqs, power_db, linewidth=0.5)
    ax[1, 0].set_title("Спектр мощности, дБ")
    ax[1, 0].set_xlabel("Частота, Гц")
    ax[1, 1].specgram(signal, Fs=sr, NFFT=1024, noverlap=512, cmap="magma")
    ax[1, 1].set_title("Спектрограмма")
    ax[1, 1].set_xlabel("Время, с")
    ax[1, 1].set_ylabel("Частота, Гц")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "sound_00_original.png"), dpi=110)
    sf.write(os.path.join(RESULTS_DIR, "sound_00_original.wav"), signal, sr)
    plt.close()

    # --- 2. Фильтры. Частоты в Гц, для каждого фильтра несколько вариантов ---
    # Формат: (название, тип, [(f1,), ...] или [(f1, f2), ...])
    filters = [
        ("ФНЧ", "lowpass",  [(500,), (2000,), (5000,)]),
        ("ФВЧ", "highpass", [(200,), (1000,), (4000,)]),
        ("Полосовой", "bandpass", [(300, 3400), (1000, 2000), (2000, 6000)]),
        ("Режекторный", "bandstop", [(900, 1100), (300, 3400), (2000, 6000)]),
    ]

    for name, kind, params_list in filters:
        for params in params_list:
            filtered = fft_filter(signal, sr, kind, *params)

            params_text = "-".join(str(p) for p in params)
            base = f"sound_{kind}_{params_text}"
            title = f"{name}, параметры (Гц): {params}"

            plot_sound_comparison(
                signal, filtered, sr, title,
                os.path.join(RESULTS_DIR, base + ".png")
            )
            sf.write(os.path.join(RESULTS_DIR, base + ".wav"), filtered, sr)
            print("Готово:", base)


#  ЗАПУСК
if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Использование: python main.py image.png sound.mp3")
        sys.exit(1)

    image_path = sys.argv[1]
    sound_path = sys.argv[2]

    plt.rcParams["figure.max_open_warning"] = 0   # чтобы matplotlib не ругался на много графиков

    process_image(image_path)
    process_sound(sound_path)

    print(f"Все результаты сохранены в папку {RESULTS_DIR} (png и wav).")

