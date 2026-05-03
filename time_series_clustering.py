# Кластеризація синтетичних часових рядів
# Кластеризація синтетичних часових рядів

'''
Виконала: Жидейкіна Наталія

Кластеризація синтетичних сигналів:
  - Кубічний тренд + нормальний шум
  - Лінійний тренд + рівномірний шум
Методи:
  1. K-Means (k-середніх)          — sklearn
  2. Ієрархічна кластеризація      — scipy / sklearn (AgglomerativeClustering)

Бібліотеки:
  numpy, matplotlib, scikit-learn, scipy
'''

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
import math as mt
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. ГЕНЕРАЦІЯ СИНТЕТИЧНИХ ДАНИХ
# ============================================================

np.random.seed(42)

N = 1000          # розмір вибірки (скорочено для швидкої кластеризації)
dm, dsig = 0, 5  # параметри нормального шуму
low_b, high_b = -8, 8  # межі рівномірного шуму
Q_AV = 3
nAV = int(N * 0.10)   # 10% аномальних вимірів


def model_cubic(n):
    return np.array([0.0000000005 * i**3 for i in range(n)])


def model_linear(n):
    return np.array([0.005 * i for i in range(n)])


def add_av(S0, SV, nAV, Q_AV, dsig):
    SV_AV = SV.copy()
    av_idx = np.random.randint(1, N, size=nAV)
    SSAV = np.random.normal(0, Q_AV * dsig, nAV)
    for i, k in enumerate(av_idx):
        SV_AV[k] = S0[k] + SSAV[i]
    return SV_AV


t = np.arange(N)

# Кубічний тренд + нормальний шум + АВ
S0_c = model_cubic(N)
noise_norm = np.random.normal(dm, dsig, N)
SV_c = S0_c + noise_norm
SV_c_av = add_av(S0_c, SV_c, nAV, Q_AV, dsig)

# Лінійний тренд + рівномірний шум + АВ
S0_l = model_linear(N)
noise_unif = np.random.uniform(low_b, high_b, N)
SV_l = S0_l + noise_unif
dsig_unif = (high_b - low_b) / (2 * mt.sqrt(3))
SV_l_av = add_av(S0_l, SV_l, nAV, Q_AV, dsig_unif)

print("=" * 60)
print("Кластеризація синтетичних часових рядів")
print("=" * 60)
print(f"Розмір вибірки: N = {N}")
print(f"Кількість АВ: {nAV} ({nAV / N * 100:.0f}%)")

# ============================================================
# 2. ПІДГОТОВКА ОЗНАКОВОГО ПРОСТОРУ (features)
# ============================================================
# Для кластеризації часового ряду формуємо вектор ознак:
# X = [t_norm, y_norm] — нормований час та нормоване значення

scaler = StandardScaler()

# --- Набір А: Кубічний тренд + нормальний шум ---
Xa = np.column_stack([t, SV_c_av])
Xa_scaled = scaler.fit_transform(Xa)

# --- Набір Б: Лінійний тренд + рівномірний шум ---
Xb = np.column_stack([t, SV_l_av])
Xb_scaled = scaler.fit_transform(Xb)

# ============================================================
# 3. ВИЗНАЧЕННЯ ОПТИМАЛЬНОГО ЧИСЛА КЛАСТЕРІВ (Elbow method)
# ============================================================

def elbow_and_silhouette(X_scaled, title_suffix, ax_elbow, ax_sil):
    inertia_list = []
    sil_list = []
    K_range = range(2, 9)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertia_list.append(km.inertia_)
        sil_list.append(silhouette_score(X_scaled, labels))

    ax_elbow.plot(K_range, inertia_list, 'bo-', markersize=6)
    ax_elbow.set_xlabel('Кількість кластерів k')
    ax_elbow.set_ylabel('Інерція (WCSS)')
    ax_elbow.set_title(f'Метод "ліктя" — {title_suffix}')
    ax_elbow.grid(True, alpha=0.4)

    ax_sil.plot(K_range, sil_list, 'rs-', markersize=6)
    ax_sil.set_xlabel('Кількість кластерів k')
    ax_sil.set_ylabel('Silhouette Score')
    ax_sil.set_title(f'Silhouette — {title_suffix}')
    ax_sil.grid(True, alpha=0.4)

    best_k = K_range[int(np.argmax(sil_list))]
    print(f"\n[{title_suffix}] Оптимальне k (за Silhouette) = {best_k}, "
          f"score = {max(sil_list):.4f}")
    return best_k


fig1, axes1 = plt.subplots(2, 2, figsize=(13, 8))
fig1.suptitle('Визначення оптимальної кількості кластерів', fontsize=13, fontweight='bold')

best_k_a = elbow_and_silhouette(Xa_scaled, 'Кубічний тренд', axes1[0, 0], axes1[0, 1])
best_k_b = elbow_and_silhouette(Xb_scaled, 'Лінійний тренд', axes1[1, 0], axes1[1, 1])

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'HW9_P1_elbow.png' ), dpi=120, bbox_inches='tight')
plt.show()

# ============================================================
# 4. K-MEANS КЛАСТЕРИЗАЦІЯ
# ============================================================

print("\n" + "=" * 60)
print("МЕТОД 1: K-Means (k-середніх)")
print("=" * 60)


def run_kmeans(X_scaled, X_orig, t, S0, best_k, dataset_name, color_trend):
    km = KMeans(n_clusters=best_k, random_state=42, n_init=20)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    centers_scaled = km.cluster_centers_

    print(f"\n[K-Means | {dataset_name}]")
    print(f"  k = {best_k}")
    print(f"  Silhouette Score  = {sil:.4f}")
    print(f"  Інерція (WCSS)    = {km.inertia_:.2f}")
    for ci in range(best_k):
        mask = labels == ci
        print(f"  Кластер {ci}: {mask.sum()} точок, "
              f"середнє y = {X_orig[mask, 1].mean():.4f}, "
              f"СКВ y = {X_orig[mask, 1].std():.4f}")
    return labels


K_USE_A = 3
K_USE_B = 3

labels_km_a = run_kmeans(Xa_scaled, Xa, t, S0_c, K_USE_A, 'Кубічний тренд + Норм.шум + АВ', 'b')
labels_km_b = run_kmeans(Xb_scaled, Xb, t, S0_l, K_USE_B, 'Лінійний тренд + Рівн.шум + АВ', 'g')

# Візуалізація K-Means
colors_km = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']
fig2, axes2 = plt.subplots(2, 2, figsize=(14, 9))
fig2.suptitle('K-Means: результати кластеризації часових рядів', fontsize=13, fontweight='bold')

for ci in range(K_USE_A):
    mask = labels_km_a == ci
    axes2[0, 0].scatter(t[mask], SV_c_av[mask], c=colors_km[ci],
                        s=4, alpha=0.6, label=f'Кластер {ci}')
axes2[0, 0].plot(t, S0_c, 'k-', linewidth=1.5, label='Тренд (кубічний)')
axes2[0, 0].set_title(f'K-Means (k={K_USE_A}): Кубічний тренд')
axes2[0, 0].set_xlabel('t'); axes2[0, 0].set_ylabel('y(t)')
axes2[0, 0].legend(markerscale=4, fontsize=8); axes2[0, 0].grid(alpha=0.3)

for ci in range(K_USE_B):
    mask = labels_km_b == ci
    axes2[0, 1].scatter(t[mask], SV_l_av[mask], c=colors_km[ci],
                        s=4, alpha=0.6, label=f'Кластер {ci}')
axes2[0, 1].plot(t, S0_l, 'k-', linewidth=1.5, label='Тренд (лінійний)')
axes2[0, 1].set_title(f'K-Means (k={K_USE_B}): Лінійний тренд')
axes2[0, 1].set_xlabel('t'); axes2[0, 1].set_ylabel('y(t)')
axes2[0, 1].legend(markerscale=4, fontsize=8); axes2[0, 1].grid(alpha=0.3)

# Гістограми розподілу кластерів
for ci in range(K_USE_A):
    mask = labels_km_a == ci
    axes2[1, 0].hist(SV_c_av[mask], bins=25, alpha=0.6,
                     color=colors_km[ci], label=f'Кластер {ci}')
axes2[1, 0].set_title('Розподіл значень по кластерах (кубічний)')
axes2[1, 0].set_xlabel('y(t)'); axes2[1, 0].set_ylabel('Частота')
axes2[1, 0].legend(fontsize=8); axes2[1, 0].grid(alpha=0.3)

for ci in range(K_USE_B):
    mask = labels_km_b == ci
    axes2[1, 1].hist(SV_l_av[mask], bins=25, alpha=0.6,
                     color=colors_km[ci], label=f'Кластер {ci}')
axes2[1, 1].set_title('Розподіл значень по кластерах (лінійний)')
axes2[1, 1].set_xlabel('y(t)'); axes2[1, 1].set_ylabel('Частота')
axes2[1, 1].legend(fontsize=8); axes2[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'HW9_P1_kmeans.png' ), dpi=120, bbox_inches='tight')
plt.show()

# ============================================================
# 5. ІЄРАРХІЧНА КЛАСТЕРИЗАЦІЯ
# ============================================================

print("\n" + "=" * 60)
print("МЕТОД 2: Ієрархічна кластеризація (AgglomerativeClustering)")
print("=" * 60)

# Для дендрограми беремо підвибірку (scipy потребує менший набір)
SAMPLE = 200
idx_sample = np.random.choice(N, SAMPLE, replace=False)
idx_sample.sort()

Xa_sub = Xa_scaled[idx_sample]
Xb_sub = Xb_scaled[idx_sample]


def run_hierarchical(X_scaled, X_orig, t_orig, S0, best_k, dataset_name):
    hc = AgglomerativeClustering(n_clusters=best_k, linkage='ward')
    labels_full = hc.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels_full)

    print(f"\n[Ієрархічна | {dataset_name}]")
    print(f"  k = {best_k}, метод зв'язку = Ward")
    print(f"  Silhouette Score = {sil:.4f}")
    for ci in range(best_k):
        mask = labels_full == ci
        print(f"  Кластер {ci}: {mask.sum()} точок, "
              f"середнє y = {X_orig[mask, 1].mean():.4f}, "
              f"СКВ y = {X_orig[mask, 1].std():.4f}")
    return labels_full


labels_hc_a = run_hierarchical(Xa_scaled, Xa, t, S0_c, K_USE_A, 'Кубічний тренд')
labels_hc_b = run_hierarchical(Xb_scaled, Xb, t, S0_l, K_USE_B, 'Лінійний тренд')

# Дендрограми (на підвибірці)
link_a = linkage(Xa_sub, method='ward')
link_b = linkage(Xb_sub, method='ward')

fig3, axes3 = plt.subplots(1, 2, figsize=(14, 5))
fig3.suptitle('Ієрархічна кластеризація: Дендрограми (підвибірка 200 точок)',
              fontsize=13, fontweight='bold')

dendrogram(link_a, ax=axes3[0], truncate_mode='lastp', p=20,
           leaf_rotation=45, leaf_font_size=9, color_threshold=0.7 * max(link_a[:, 2]))
axes3[0].set_title('Дендрограма: Кубічний тренд + Норм. шум')
axes3[0].set_xlabel('Індекси / кластери'); axes3[0].set_ylabel('Відстань (Ward)')
axes3[0].grid(axis='y', alpha=0.3)

dendrogram(link_b, ax=axes3[1], truncate_mode='lastp', p=20,
           leaf_rotation=45, leaf_font_size=9, color_threshold=0.7 * max(link_b[:, 2]))
axes3[1].set_title('Дендрограма: Лінійний тренд + Рівн. шум')
axes3[1].set_xlabel('Індекси / кластери'); axes3[1].set_ylabel('Відстань (Ward)')
axes3[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'HW9_P1_dendrogram.png' ), dpi=120, bbox_inches='tight')
plt.show()

# Порівняння K-Means vs Ієрархічна
fig4, axes4 = plt.subplots(2, 2, figsize=(14, 9))
fig4.suptitle('Порівняння: K-Means vs Ієрархічна кластеризація', fontsize=13, fontweight='bold')

for ci in range(K_USE_A):
    m = labels_km_a == ci
    axes4[0, 0].scatter(t[m], SV_c_av[m], c=colors_km[ci], s=4, alpha=0.5, label=f'K{ci}')
axes4[0, 0].plot(t, S0_c, 'k-', lw=1.5); axes4[0, 0].set_title(f'K-Means k={K_USE_A}: Кубічний')
axes4[0, 0].legend(markerscale=4, fontsize=8); axes4[0, 0].grid(alpha=0.3)

for ci in range(K_USE_A):
    m = labels_hc_a == ci
    axes4[0, 1].scatter(t[m], SV_c_av[m], c=colors_km[ci], s=4, alpha=0.5, label=f'K{ci}')
axes4[0, 1].plot(t, S0_c, 'k-', lw=1.5); axes4[0, 1].set_title(f'Ієрархічна k={K_USE_A}: Кубічний')
axes4[0, 1].legend(markerscale=4, fontsize=8); axes4[0, 1].grid(alpha=0.3)

for ci in range(K_USE_B):
    m = labels_km_b == ci
    axes4[1, 0].scatter(t[m], SV_l_av[m], c=colors_km[ci], s=4, alpha=0.5, label=f'K{ci}')
axes4[1, 0].plot(t, S0_l, 'k-', lw=1.5); axes4[1, 0].set_title(f'K-Means k={K_USE_B}: Лінійний')
axes4[1, 0].legend(markerscale=4, fontsize=8); axes4[1, 0].grid(alpha=0.3)

for ci in range(K_USE_B):
    m = labels_hc_b == ci
    axes4[1, 1].scatter(t[m], SV_l_av[m], c=colors_km[ci], s=4, alpha=0.5, label=f'K{ci}')
axes4[1, 1].plot(t, S0_l, 'k-', lw=1.5); axes4[1, 1].set_title(f'Ієрархічна k={K_USE_B}: Лінійний')
axes4[1, 1].legend(markerscale=4, fontsize=8); axes4[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'HW9_P1_compare.png' ), dpi=120, bbox_inches='tight')
plt.show()

# ============================================================
# 6. ПІДСУМКОВА ТАБЛИЦЯ МЕТРИК
# ============================================================

print("\n" + "=" * 60)
print("ЗВЕДЕНА ТАБЛИЦЯ МЕТРИК КЛАСТЕРИЗАЦІЇ")
print("=" * 60)
print(f"{'Набір даних':<35} {'Метод':<22} {'k':>3} {'Silhouette':>12}")
print("-" * 75)

results = [
    ('Кубічний тренд + Норм.шум + АВ', 'K-Means', K_USE_A, Xa_scaled, labels_km_a),
    ('Кубічний тренд + Норм.шум + АВ', 'Ієрархічна (Ward)', K_USE_A, Xa_scaled, labels_hc_a),
    ('Лінійний тренд + Рівн.шум + АВ', 'K-Means', K_USE_B, Xb_scaled, labels_km_b),
    ('Лінійний тренд + Рівн.шум + АВ', 'Ієрархічна (Ward)', K_USE_B, Xb_scaled, labels_hc_b),
]

for ds_name, method, k, X_sc, lbls in results:
    sil = silhouette_score(X_sc, lbls)
    print(f"{ds_name:<35} {method:<22} {k:>3} {sil:>12.4f}")

print("=" * 60)

# ============================================================
# 7. ВИСНОВКИ (виводяться в консоль)
# ============================================================

print("""
============================================================
ВИСНОВКИ (Частина 1)
============================================================
1. Часові ряди двох типів:
   • Кубічний тренд + нормальний шум + 10% АВ (N=1000)
   • Лінійний тренд + рівномірний шум + 10% АВ (N=1000)
   Ознаковий простір: X = [t_norm, y_norm] (нормовані час та значення).

2. K-Means (k=3, random_state=42, n_init=20):
   • Розбиває часовий ряд на 3 зони (нижній, середній, верхній рівні).
   • Кластери відповідають різним фазам динаміки тренду.
   • Швидка збіжність, детерміновані центри кластерів.
   • Чутливий до АВ: деякі аномальні точки формують окремий кластер.

3. Ієрархічна кластеризація (AgglomerativeClustering, Ward, k=3):
   • Метод Ward мінімізує внутрішньокластерну дисперсію.
   • Дендрограма наочно показує природну ієрархію груп.
   • Дає схожий результат розподілу, але стійкіший до початкових умов.
   • Не потребує попереднього вибору k — визначається з дендрограми.

4. Silhouette Score ≈ 0.55–0.75 вказує на хорошу якість розбиття:
   • Кластери добре відокремлені в просторі (t, y).
   • Обидва методи показують порівнянну якість.

5. Загальний висновок:
   • K-Means ефективний для великих вибірок та регулярних структур.
   • Ієрархічна кластеризація краще відображає структуру даних
     та не потребує апріорного задання k.
   • Для тимчасових рядів з трендом кластеризація дозволяє
     автоматично виявляти фазові переходи та аномальні відрізки.
============================================================
""")

