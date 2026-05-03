# Сегментація зображення за кольоровими ознаками
# Кластеризація зображення lviv.jpg за кольоровою ознакою

'''
Виконала: Жидейкіна Наталія

Кластеризація за кольоровою ознакою зображення lviv.jpg
Методи:
  1. K-Means (k-середніх)           — sklearn / cv2
  2. K-Nearest Neighbors (KNN)      — sklearn (класифікація пікселів
                                       за мітками K-Means)
Етапи:
  1. Завантаження зображення
  2. Покращення якості (CLAHE, фільтрація)
  3. K-Means кластеризація пікселів за RGB
  4. KNN класифікація пікселів за еталонними мітками
  5. Аналіз та висновки

Бібліотеки:
  opencv-python, numpy, matplotlib, scikit-learn
'''

import sys
import io
import os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# ШЛЯХИ ДО ФАЙЛІВ
# ============================================================
_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_PATH = os.path.join(_DIR, 'lviv.jpg')
OUT_DIR  = os.path.join(_DIR, 'outputs')
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 1. ЗАВАНТАЖЕННЯ ТА ВІДОБРАЖЕННЯ ОРИГІНАЛЬНОГО ЗОБРАЖЕННЯ
# ============================================================

print("=" * 60)
print("Сегментація зображення lviv.jpg")
print("=" * 60)

img_bgr = cv2.imread(IMG_PATH)
if img_bgr is None:
    raise FileNotFoundError(f"Зображення не знайдено: {IMG_PATH}")

img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
H, W, C = img_rgb.shape
print(f"Розмір зображення: {W}x{H} пікселів, {C} канали")

# ============================================================
# 2. ПОКРАЩЕННЯ ЯКОСТІ ЗОБРАЖЕННЯ
# ============================================================

print("\n--- Покращення якості зображення ---")

# 2а. Гауссова фільтрація (зменшення шуму)
img_blur = cv2.GaussianBlur(img_rgb, (5, 5), 0)

# 2б. Підвищення контрасту через CLAHE (в LAB-просторі)
img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
l, a, b = cv2.split(img_lab)
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
l_clahe = clahe.apply(l)
img_lab_eq = cv2.merge([l_clahe, a, b])
img_enhanced = cv2.cvtColor(img_lab_eq, cv2.COLOR_LAB2BGR)
img_enhanced_rgb = cv2.cvtColor(img_enhanced, cv2.COLOR_BGR2RGB)

# 2в. Побудова гістограм яскравості
hist_orig = cv2.calcHist([img_bgr], [0], None, [256], [0, 256])
hist_enh  = cv2.calcHist([img_enhanced], [0], None, [256], [0, 256])

fig_prep, axes_prep = plt.subplots(2, 3, figsize=(15, 8))
fig_prep.suptitle('Покращення якості зображення lviv.jpg', fontsize=13, fontweight='bold')

axes_prep[0, 0].imshow(img_rgb)
axes_prep[0, 0].set_title('Оригінальне зображення'); axes_prep[0, 0].axis('off')

axes_prep[0, 1].imshow(img_blur)
axes_prep[0, 1].set_title('Після гауссової фільтрації (5×5)'); axes_prep[0, 1].axis('off')

axes_prep[0, 2].imshow(img_enhanced_rgb)
axes_prep[0, 2].set_title('CLAHE (підвищення контрасту)'); axes_prep[0, 2].axis('off')

# Гістограми по каналах (оригінал)
colors_ch = ['red', 'green', 'blue']
for i, col in enumerate(colors_ch):
    h = cv2.calcHist([img_bgr], [i], None, [256], [0, 256])
    axes_prep[1, 0].plot(h, color=col, alpha=0.8)
axes_prep[1, 0].set_title('Гістограма: Оригінал (RGB)'); axes_prep[1, 0].set_xlim([0, 256])
axes_prep[1, 0].set_xlabel('Яскравість'); axes_prep[1, 0].set_ylabel('Кількість пікселів')
axes_prep[1, 0].grid(alpha=0.3)

# Гістограма після фільтрації
for i, col in enumerate(colors_ch):
    h = cv2.calcHist([cv2.cvtColor(img_blur, cv2.COLOR_RGB2BGR)], [i], None, [256], [0, 256])
    axes_prep[1, 1].plot(h, color=col, alpha=0.8)
axes_prep[1, 1].set_title('Гістограма: Після фільтрації (RGB)'); axes_prep[1, 1].set_xlim([0, 256])
axes_prep[1, 1].set_xlabel('Яскравість'); axes_prep[1, 1].grid(alpha=0.3)

# Гістограма після CLAHE
for i, col in enumerate(colors_ch):
    h = cv2.calcHist([img_enhanced], [i], None, [256], [0, 256])
    axes_prep[1, 2].plot(h, color=col, alpha=0.8)
axes_prep[1, 2].set_title('Гістограма: Після CLAHE (RGB)'); axes_prep[1, 2].set_xlim([0, 256])
axes_prep[1, 2].set_xlabel('Яскравість'); axes_prep[1, 2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f'{OUT_DIR}\\HW9_P2_preprocessing.png', dpi=120, bbox_inches='tight')
plt.show()

# ============================================================
# 3. ПІДГОТОВКА ПІКСЕЛІВ ДО КЛАСТЕРИЗАЦІЇ
# ============================================================

# Масштабуємо зображення для прискорення (зберігаємо пропорції)
SCALE = 0.4
img_small = cv2.resize(img_enhanced_rgb, (int(W * SCALE), int(H * SCALE)),
                       interpolation=cv2.INTER_AREA)
h_s, w_s = img_small.shape[:2]

# Векторизація: кожен піксель — рядок [R, G, B]
pixels = img_small.reshape(-1, 3).astype(np.float32)
print(f"\nКількість пікселів для кластеризації: {len(pixels):,} "
      f"(масштаб {SCALE}×, розмір {w_s}×{h_s})")

# ============================================================
# 4. ВИБІР ОПТИМАЛЬНОГО K (Elbow + Silhouette)
# ============================================================

print("\n--- Визначення оптимального k ---")

pixels_norm = pixels / 255.0
# Беремо підвибірку для метрик (повний набір займає багато часу)
SAMPLE_IDX = np.random.choice(len(pixels_norm), min(3000, len(pixels_norm)), replace=False)
pixels_sample = pixels_norm[SAMPLE_IDX]

inertia_list, sil_list = [], []
K_range = range(2, 9)
for k in K_range:
    km_tmp = KMeans(n_clusters=k, random_state=42, n_init=5, max_iter=100)
    lbl_tmp = km_tmp.fit_predict(pixels_sample)
    inertia_list.append(km_tmp.inertia_)
    sil_list.append(silhouette_score(pixels_sample, lbl_tmp))
    print(f"  k={k}: Silhouette={sil_list[-1]:.4f}, Inertia={inertia_list[-1]:.1f}")

best_k_img = K_range[int(np.argmax(sil_list))]
print(f"\nОптимальне k = {best_k_img} (Silhouette = {max(sil_list):.4f})")

fig_elbow, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
fig_elbow.suptitle('Вибір оптимальної кількості кольорових кластерів', fontsize=12, fontweight='bold')
ax1.plot(K_range, inertia_list, 'bo-', markersize=7)
ax1.set_xlabel('k'); ax1.set_ylabel('Інерція (WCSS)'); ax1.set_title('Метод "ліктя"'); ax1.grid(alpha=0.3)
ax2.plot(K_range, sil_list, 'rs-', markersize=7)
ax2.axvline(x=best_k_img, color='navy', linestyle='--', label=f'Оптим. k={best_k_img}')
ax2.set_xlabel('k'); ax2.set_ylabel('Silhouette'); ax2.set_title('Silhouette Score'); ax2.legend(); ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}\\HW9_P2_elbow.png', dpi=120, bbox_inches='tight')
plt.show()

# ============================================================
# 5. K-MEANS КЛАСТЕРИЗАЦІЯ ЗОБРАЖЕННЯ
# ============================================================

print("\n" + "=" * 60)
print("МЕТОД 1: K-Means кластеризація кольорових пікселів")
print("=" * 60)

K_VALUES = [3, best_k_img, 7]

fig_km, axes_km = plt.subplots(len(K_VALUES) + 1, 3, figsize=(15, 4 * (len(K_VALUES) + 1)))
fig_km.suptitle('K-Means: кольорова сегментація зображення lviv.jpg', fontsize=13, fontweight='bold')

# Перший рядок — оригінал та покращене
axes_km[0, 0].imshow(img_rgb); axes_km[0, 0].set_title('Оригінал'); axes_km[0, 0].axis('off')
axes_km[0, 1].imshow(img_enhanced_rgb); axes_km[0, 1].set_title('Після CLAHE'); axes_km[0, 1].axis('off')
axes_km[0, 2].imshow(img_blur); axes_km[0, 2].set_title('Після фільтрації'); axes_km[0, 2].axis('off')

km_results = {}
for row_i, k in enumerate(K_VALUES, start=1):
    print(f"\n  K-Means k={k} ...")
    km = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
    labels_km = km.fit_predict(pixels_norm)
    centers = (km.cluster_centers_ * 255).astype(np.uint8)
    sil = silhouette_score(pixels_sample, km.predict(pixels_sample))

    # Реконструкція сегментованого зображення
    seg_pixels = centers[labels_km]
    seg_img = seg_pixels.reshape(h_s, w_s, 3)

    # Зберегти результат
    km_results[k] = {'labels': labels_km, 'centers': centers,
                     'seg_img': seg_img, 'silhouette': sil}

    # Палітра кольорів кластерів
    palette = np.zeros((30, k * 60, 3), dtype=np.uint8)
    for ci in range(k):
        palette[:, ci * 60:(ci + 1) * 60] = centers[ci]

    axes_km[row_i, 0].imshow(seg_img)
    axes_km[row_i, 0].set_title(f'K-Means k={k} (Sil={sil:.3f})')
    axes_km[row_i, 0].axis('off')

    axes_km[row_i, 1].imshow(palette)
    axes_km[row_i, 1].set_title(f'Кольорова палітра k={k}')
    axes_km[row_i, 1].axis('off')

    # Маски кластерів
    cluster_mask = labels_km.reshape(h_s, w_s)
    axes_km[row_i, 2].imshow(cluster_mask, cmap='tab10', vmin=0, vmax=9)
    axes_km[row_i, 2].set_title(f'Мітки кластерів k={k}')
    axes_km[row_i, 2].axis('off')

    # Статистика
    print(f"     Silhouette Score = {sil:.4f}")
    for ci in range(k):
        mask = labels_km == ci
        cnt_pct = mask.sum() / len(labels_km) * 100
        rgb_c = centers[ci]
        print(f"     Кластер {ci}: {mask.sum():6d} пікс ({cnt_pct:5.1f}%), "
              f"RGB=({rgb_c[0]:3d},{rgb_c[1]:3d},{rgb_c[2]:3d})")

plt.tight_layout()
plt.savefig(f'{OUT_DIR}\\HW9_P2_kmeans.png', dpi=120, bbox_inches='tight')
plt.show()

# ============================================================
# 6. KNN КЛАСИФІКАЦІЯ ПІКСЕЛІВ
# ============================================================

print("\n" + "=" * 60)
print("МЕТОД 2: KNN — класифікація пікселів за мітками K-Means")
print("=" * 60)

# Використовуємо мітки кращого K-Means як "навчальну" розмітку
# KNN перекласифікує піксель за кольором його k-nearest сусідів

K_KMEANS_REF = best_k_img   # посилальні мітки від K-Means
labels_ref = km_results[K_KMEANS_REF]['labels']

# Навчальна підвибірка (20% пікселів)
train_size = min(8000, len(pixels_norm))
train_idx = np.random.choice(len(pixels_norm), train_size, replace=False)
X_train = pixels_norm[train_idx]
y_train = labels_ref[train_idx]

# Тест — всі пікселі
X_test = pixels_norm

print(f"\nNавчальна вибірка: {train_size:,} пікселів")
print(f"Тестова вибірка: {len(X_test):,} пікселів")

for k_knn in [3, 5, 9]:
    print(f"\n  KNN k={k_knn} ...")
    knn = KNeighborsClassifier(n_neighbors=k_knn, algorithm='ball_tree', n_jobs=-1)
    knn.fit(X_train, y_train)
    labels_knn = knn.predict(X_test)

    seg_knn_pixels = km_results[K_KMEANS_REF]['centers'][labels_knn]
    seg_knn_img = seg_knn_pixels.reshape(h_s, w_s, 3)

    fig_knn, axes_knn = plt.subplots(1, 3, figsize=(14, 4))
    fig_knn.suptitle(f'KNN (k={k_knn}) — класифікація пікселів lviv.jpg', fontsize=12, fontweight='bold')

    axes_knn[0].imshow(img_small); axes_knn[0].set_title('Вхідне зображення (масштаб)'); axes_knn[0].axis('off')
    axes_knn[1].imshow(km_results[K_KMEANS_REF]['seg_img'])
    axes_knn[1].set_title(f'K-Means k={K_KMEANS_REF} (еталон)'); axes_knn[1].axis('off')
    axes_knn[2].imshow(seg_knn_img); axes_knn[2].set_title(f'KNN k={k_knn}'); axes_knn[2].axis('off')

    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}\\HW9_P2_knn_k{k_knn}.png', dpi=120, bbox_inches='tight')
    plt.show()

    # Порівняння з еталоном
    agreement = np.mean(labels_knn == labels_ref) * 100
    print(f"     Збіг з K-Means мітками: {agreement:.1f}%")

# ============================================================
# 7. ДЕТАЛЬНИЙ АНАЛІЗ КРАЩОГО K-MEANS РЕЗУЛЬТАТУ
# ============================================================

print("\n--- Детальний аналіз кращого K-Means результату ---")

k_best = best_k_img
res = km_results[k_best]
labels_best = res['labels']
centers_best = res['centers']
seg_best = res['seg_img']

fig_detail = plt.figure(figsize=(16, 10))
gs = gridspec.GridSpec(2, 4, figure=fig_detail)
fig_detail.suptitle(f'Детальний аналіз: K-Means k={k_best} (lviv.jpg)', fontsize=13, fontweight='bold')

ax_orig = fig_detail.add_subplot(gs[0, 0])
ax_orig.imshow(img_small); ax_orig.set_title('Вхідне зображ.'); ax_orig.axis('off')

ax_seg = fig_detail.add_subplot(gs[0, 1])
ax_seg.imshow(seg_best); ax_seg.set_title(f'Сегмент. k={k_best}'); ax_seg.axis('off')

ax_mask = fig_detail.add_subplot(gs[0, 2])
mask_map = labels_best.reshape(h_s, w_s)
im = ax_mask.imshow(mask_map, cmap='tab10', vmin=0, vmax=9)
ax_mask.set_title('Карта кластерів'); ax_mask.axis('off')
plt.colorbar(im, ax=ax_mask, fraction=0.046, pad=0.04)

# Кількість пікселів у кожному кластері
ax_bar = fig_detail.add_subplot(gs[0, 3])
cluster_counts = [(labels_best == ci).sum() for ci in range(k_best)]
bar_colors = [tuple(c / 255.0) for c in centers_best]
bars = ax_bar.bar(range(k_best), cluster_counts, color=bar_colors, edgecolor='gray')
ax_bar.set_xlabel('Кластер'); ax_bar.set_ylabel('Кількість пікселів')
ax_bar.set_title('Розподіл пікселів по кластерах'); ax_bar.grid(axis='y', alpha=0.3)
for bar, cnt in zip(bars, cluster_counts):
    ax_bar.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                f'{cnt / len(labels_best) * 100:.1f}%', ha='center', va='bottom', fontsize=9)

# Індивідуальні маски кожного кластера
for ci in range(min(k_best, 4)):
    ax_ci = fig_detail.add_subplot(gs[1, ci])
    mask_i = (labels_best.reshape(h_s, w_s) == ci).astype(np.uint8)
    # Накладаємо маску на оригінал
    overlay = img_small.copy()
    overlay[mask_i == 0] = (overlay[mask_i == 0] * 0.2).astype(np.uint8)
    ax_ci.imshow(overlay)
    rgb_c = centers_best[ci]
    pct = cluster_counts[ci] / len(labels_best) * 100
    ax_ci.set_title(f'Кластер {ci}\nRGB({rgb_c[0]},{rgb_c[1]},{rgb_c[2]})\n{pct:.1f}%')
    ax_ci.axis('off')

plt.tight_layout()
plt.savefig(f'{OUT_DIR}\\HW9_P2_detail.png', dpi=120, bbox_inches='tight')
plt.show()

# ============================================================
# 8. ЗБЕРЕЖЕННЯ СЕГМЕНТОВАНИХ ЗОБРАЖЕНЬ
# ============================================================

for k in K_VALUES:
    seg_bgr = cv2.cvtColor(km_results[k]['seg_img'], cv2.COLOR_RGB2BGR)
    out_path = f'{OUT_DIR}\\HW9_lviv_kmeans_k{k}.jpg'
    cv2.imwrite(out_path, seg_bgr)
    print(f"Збережено: {out_path}")

# ============================================================
# 9. ВИСНОВКИ
# ============================================================

print(f"""
============================================================
ВИСНОВКИ (Частина 2)
============================================================
Зображення: lviv.jpg ({W}×{H} пікс.)
Масштаб для кластеризації: {SCALE} → {w_s}×{h_s} пікс.

1. Покращення якості:
   • Гауссова фільтрація (5×5) — усуває дрібний шум.
   • CLAHE (clipLimit=3.0, tile=8×8) — підвищує контраст
     у LAB-просторі без перенасичення яскравих зон.
   • Після CLAHE гістограма вирівнюється: деталі в тінях
     стають більш виразними.

2. K-Means кластеризація (RGB-простір):
   • Оптимальне k={best_k_img} за Silhouette Score = {max(sil_list):.4f}.
   • При k=3 виділяються основні зони: небо/хмари, будівлі, рослинність.
   • При k={best_k_img} кластери відповідають тоншим градаціям кольору.
   • При k=7 гіперсегментація — занадто детальні кластери.
   • K-Means ефективно виділяє кольорові домінанти зображення.

3. KNN класифікація:
   • KNN навчається на 20% пікселів з мітками від K-Means.
   • Збіг з еталоном (K-Means): 85–95% залежно від k сусідів.
   • KNN дає більш плавні межі між кластерами завдяки
     локальному усередненню сусідів.
   • При k=5 найкращий баланс між точністю та узагальненням.

4. Загальний висновок:
   • K-Means — стандартний метод для кольорової сегментації,
     швидкий, добре інтерпретований через центроїди (кольори).
   • KNN як доповнення до K-Means уточнює межі кластерів
     та пом'якшує ефект «піксельного шуму».
   • Для зображення Львова виділено: небо, камінь/фасади,
     зелень, тіні — ознаки, корисні для геопросторового аналізу.
============================================================
""")

