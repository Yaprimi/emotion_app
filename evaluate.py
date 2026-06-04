"""
evaluate.py — Оцінка якості моделі EfficientNetV2B0 / FER2013
==============================================================
Відповідає Розділу 5 курсової / дипломної роботи.
Запускати ПІСЛЯ train.py — файл efficientnet_fer2013.h5 має існувати.

Середовище : Windows 10 | Python 3.10 | TensorFlow 2.10.1
             numpy 1.23.x | scikit-learn >= 1.7.2
             matplotlib >= 3.10.9 | seaborn 0.12–0.13

Вихідні файли (папка evaluation_results/):
  training_history.png      — криві loss / accuracy / AUC (потребує *.pkl)
  confusion_matrix.png      — абсолютна + нормалізована матриця похибок
  roc_curves.png            — ROC One-vs-Rest для 7 класів
  predictions_examples.png  — сітка 3×7 з прикладами передбачень
  classification_report.txt — текстовий звіт sklearn

─── Щоб побудувати криві навчання, додайте до train.py ───────────────────────
    import pickle
    # одразу після history_phase1 = model.fit(...):
    with open('history_phase1.pkl', 'wb') as _f:
        pickle.dump(history_phase1.history, _f)
    # одразу після history_phase2 = model.fit(...):
    with open('history_phase2.pkl', 'wb') as _f:
        pickle.dump(history_phase2.history, _f)
──────────────────────────────────────────────────────────────────────────────
"""

# ── Стандартна бібліотека ──────────────────────────────────────────────────────
import os
import pathlib
import pickle

# ── Third-party ────────────────────────────────────────────────────────────────
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize

# ── TensorFlow / Keras ─────────────────────────────────────────────────────────
import tensorflow as tf
from tensorflow.keras.metrics import AUC as KerasAUC


# ══════════════════════════════════════════════════════════════════════════════
# 0.  GPU — динамічне виділення пам'яті (TF 2.10.1 / Windows 10)
#     У TF >= 2.11 метод перейшов у tf.config.set_memory_growth().
#     TF 2.10.x — остання версія з нативною підтримкою GPU на Windows без WSL2.
# ══════════════════════════════════════════════════════════════════════════════
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for _gpu in gpus:
        tf.config.experimental.set_memory_growth(_gpu, True)
    print(f'[GPU] Знайдено {len(gpus)} GPU(s), увімкнено memory growth.')
else:
    print('[GPU] GPU не знайдено — використовується CPU.')

print('[GPU] УВАГА: якщо GPU має compute capability 12.0 (RTX 40xx),')
print('      перший запуск може тривати 10–30 хв через PTX JIT-компіляцію.')


# ══════════════════════════════════════════════════════════════════════════════
# 1.  КОНСТАНТИ — мають повністю збігатися з train.py
# ══════════════════════════════════════════════════════════════════════════════
_KR_DIR    = pathlib.Path(__file__).resolve().parent

TEST_DIR   = _KR_DIR / 'Data' / 'test'
IMG_SIZE   = 224
BATCH_SIZE = 128
NUM_CLASSES = 7
AUTOTUNE   = tf.data.AUTOTUNE

# Шляхи до збережених артефактів (відповідають train.py)
FINAL_H5_PATH   = _KR_DIR / 'efficientnet_fer2013.h5'
CHECKPOINT_PATH = _KR_DIR / 'best_model.h5'

# Опціональні pickle-файли з history (деталі — в docstring вище)
HISTORY_P1 = _KR_DIR / 'history_phase1.pkl'
HISTORY_P2 = _KR_DIR / 'history_phase2.pkl'

# Директорія для вихідних файлів
OUT_DIR = _KR_DIR / 'evaluation_results'
OUT_DIR.mkdir(exist_ok=True)

# Мітки класів: алфавітний порядок директорій = EMOTION_LABELS з train.py
EMOTION_LABELS: list[str] = [
    'angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise',
]

print(f'[CONFIG] TEST_DIR        : {TEST_DIR}')
print(f'[CONFIG] FINAL_H5_PATH   : {FINAL_H5_PATH}')
print(f'[CONFIG] OUT_DIR         : {OUT_DIR}')


# ── Утиліта: зберегти → показати → закрити ────────────────────────────────────
def _save_and_show(fig: plt.Figure, filename: str) -> None:
    """Зберігає рисунок у OUT_DIR, відображає та закриває вікно."""
    path = OUT_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print(f'  [OK] Збережено: {path}')
    plt.show()
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# [1/5]  ЗАВАНТАЖЕННЯ МОДЕЛІ
# ══════════════════════════════════════════════════════════════════════════════
print('\n[1/5] Завантаження моделі...')

if not FINAL_H5_PATH.exists():
    raise FileNotFoundError(
        f'[ERROR] Файл моделі не знайдено: {FINAL_H5_PATH}\n'
        '        Спочатку виконайте train.py.'
    )

loaded_model: tf.keras.Model = tf.keras.models.load_model(str(FINAL_H5_PATH))
print(f'[OK] Модель: {loaded_model.name}')
print(f'     Вхід  : {loaded_model.input_shape}')
print(f'     Вихід : {loaded_model.output_shape}')

# HDF5 зберігає стан компіляції; перевіряємо на випадок пошкодженого файлу
if loaded_model.optimizer is None:
    print('  [WARN] Модель без компіляції — виконуємо compile() вручну.')
    loaded_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy', KerasAUC(name='auc')],
    )


# ══════════════════════════════════════════════════════════════════════════════
# [2/5]  ТЕСТОВИЙ ДАТАСЕТ — відтворення з train.py (shuffle=False є критичним)
# ══════════════════════════════════════════════════════════════════════════════
print('\n[2/5] Завантаження тестового датасету...')

if not TEST_DIR.is_dir():
    raise FileNotFoundError(
        f'[ERROR] Директорію тестових даних не знайдено: {TEST_DIR}\n'
        '        Переконайтеся, що структура Data/test/<клас>/ існує.'
    )

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode='rgb',
    label_mode='categorical',   # one-hot, відповідає train.py
    shuffle=False,              # КРИТИЧНО: зберігає відповідність y_true ↔ y_pred
)

# Назви класів: алфавітний порядок директорій — має збігатися з EMOTION_LABELS
class_names: list[str] = test_ds.class_names
if class_names != EMOTION_LABELS:
    raise ValueError(
        f'[ERROR] Порядок класів не збігається!\n'
        f'  Очікується : {EMOTION_LABELS}\n'
        f'  Отримано   : {class_names}'
    )
print(f'[OK] Класи: {class_names}')

# Кешування + prefetch: прискорює повторні ітерації (predict + y_true + plot)
test_ds = test_ds.cache().prefetch(AUTOTUNE)
print('[OK] Тестовий датасет готовий (cache + prefetch).')

# Базова оцінка через model.evaluate() — відтворює рядок з train.py §9
print('\n     ── model.evaluate() ──────────────────────────────')
_eval_results = loaded_model.evaluate(test_ds, verbose=1)
eval_loss = float(_eval_results[0])
eval_acc  = float(_eval_results[1]) if len(_eval_results) > 1 else float('nan')
eval_auc  = float(_eval_results[2]) if len(_eval_results) > 2 else float('nan')
print(f'     Loss     : {eval_loss:.4f}')
print(f'     Accuracy : {eval_acc:.4f}  ({eval_acc * 100:.2f}%)')
print(f'     AUC (µ)  : {eval_auc:.4f}')


# ══════════════════════════════════════════════════════════════════════════════
# [3/5]  ГРАФІКИ НАВЧАННЯ  §5.2
#
# Потребує history_phase1.pkl та history_phase2.pkl.
# Для їх створення додайте до train.py (деталі — в docstring файлу):
#
#   import pickle
#   with open('history_phase1.pkl', 'wb') as _f:
#       pickle.dump(history_phase1.history, _f)
#   with open('history_phase2.pkl', 'wb') as _f:
#       pickle.dump(history_phase2.history, _f)
# ══════════════════════════════════════════════════════════════════════════════
print('\n[3/5] Графіки навчання...')


def побудувати_графіки_навчання(hist1: dict, hist2: dict) -> None:
    """
    Сітка 2×3 підграфіків.
    Рядки : Фаза 1 (заморожені шари) | Фаза 2 (fine-tuning).
    Стовпці: Функція втрат | Точність (accuracy) | AUC.

    Вертикальна пунктирна лінія позначає найкращу валідаційну епоху.
    Сітка враховує ReduceLROnPlateau (factor=0.5, patience=5) та
    EarlyStopping (patience=10, restore_best_weights=True) з train.py.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    fig.suptitle(
        'Криві навчання EfficientNetV2B0 / FER2013',
        fontsize=14, fontweight='bold',
    )

    # (ключ_train, ключ_val, підпис_осі_Y, заголовок_підграфіка)
    metrics_cfg = [
        ('loss',     'val_loss',     'Втрати (loss)',  'Функція втрат'),
        ('accuracy', 'val_accuracy', 'Точність',       'Accuracy'),
        ('auc',      'val_auc',      'AUC',            'AUC'),
    ]
    phase_cfg = [
        (hist1, 'Фаза 1 — заморожені шари',  'steelblue',   'darkorange'),
        (hist2, 'Фаза 2 — fine-tuning',       'forestgreen', 'crimson'),
    ]

    for row, (history, phase_title, c_train, c_val) in enumerate(phase_cfg):
        for col, (t_key, v_key, y_label, subtitle) in enumerate(metrics_cfg):
            ax = axes[row, col]

            # Захист від моделей без AUC-метрики
            if t_key not in history:
                ax.text(0.5, 0.5, f'Метрика "{t_key}" відсутня',
                        ha='center', va='center', transform=ax.transAxes,
                        color='gray', fontsize=9)
                ax.set_title(f'{phase_title}\n{subtitle}', fontsize=10)
                continue

            epochs = range(1, len(history[t_key]) + 1)
            ax.plot(epochs, history[t_key],
                    color=c_train, lw=2, label='Навчальна')
            ax.plot(epochs, history[v_key],
                    color=c_val, lw=2, linestyle='--', label='Валідаційна')

            # Маркер найкращої валідаційної епохи (min для loss, max для решти)
            val_vals  = history[v_key]
            best_ep   = (int(np.argmin(val_vals)) + 1
                         if 'loss' in v_key
                         else int(np.argmax(val_vals)) + 1)
            best_val  = val_vals[best_ep - 1]
            ax.axvline(best_ep, color='black', lw=1, linestyle=':', alpha=0.7,
                       label=f'Найкраща: еп.{best_ep} ({best_val:.3f})')

            ax.set_title(f'{phase_title}\n{subtitle}', fontsize=10)
            ax.set_xlabel('Епоха')
            ax.set_ylabel(y_label)
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)

    _save_and_show(fig, 'training_history.png')


if HISTORY_P1.exists() and HISTORY_P2.exists():
    with open(HISTORY_P1, 'rb') as _f:
        _hist1 = pickle.load(_f)
    with open(HISTORY_P2, 'rb') as _f:
        _hist2 = pickle.load(_f)
    побудувати_графіки_навчання(_hist1, _hist2)
else:
    _missing = [p.name for p in (HISTORY_P1, HISTORY_P2) if not p.exists()]
    print(f'  [SKIP] Не знайдено: {", ".join(_missing)}')
    print('         Додайте pickle.dump(history.history, ...) до train.py.')


# ══════════════════════════════════════════════════════════════════════════════
# [4/5]  МЕТРИКИ  §5.3 / §5.4 / §5.5
# ══════════════════════════════════════════════════════════════════════════════
print('\n[4/5] Метрики (sklearn)...')

# ── §5.3 Отримання передбачень ────────────────────────────────────────────────
# test_ds кешований — повторна ітерація безпечна та не перечитує диск
y_pred_probs: np.ndarray = loaded_model.predict(test_ds, verbose=1)  # (N, 7)
y_pred: np.ndarray       = np.argmax(y_pred_probs, axis=1)

# Справжні мітки: one-hot → індекси (label_mode='categorical' у train.py)
y_true: np.ndarray = np.concatenate([
    np.argmax(y.numpy(), axis=1) for _, y in test_ds
])

print(f'\n  Зображень : {len(y_true)}')
print(f'  Класів    : {len(np.unique(y_true))}')

# ── §5.3 classification_report (scikit-learn >= 1.7.2) ───────────────────────
report_str: str = classification_report(
    y_true, y_pred,
    target_names=class_names,
    digits=4,
)
report_dict: dict = classification_report(
    y_true, y_pred,
    target_names=class_names,
    digits=4,
    output_dict=True,
)
print('\n  === Класифікаційний звіт (тестова вибірка) ===')
print(report_str)

# Збереження в текстовий файл
_rpt_path = OUT_DIR / 'classification_report.txt'
with open(_rpt_path, 'w', encoding='utf-8') as _f:
    _f.write('EfficientNetV2B0 / FER2013 — Класифікаційний звіт\n')
    _f.write(
        f'TF 2.10.1 | sklearn | Windows 10 | Python 3.10\n'
        f'Зображень: {len(y_true)} | Класів: {len(class_names)}\n\n'
    )
    _f.write(report_str)
print(f'  [OK] Збережено: {_rpt_path}')

# ── §5.4 Матриця похибок ──────────────────────────────────────────────────────
print('\n  ── §5.4 Матриця похибок...')

cm: np.ndarray      = confusion_matrix(y_true, y_pred)
cm_norm: np.ndarray = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Абсолютна матриця (кількість зразків)
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=class_names, yticklabels=class_names,
    ax=axes[0], linewidths=0.5, linecolor='lightgray',
)
axes[0].set_title('Матриця похибок (абсолютні значення)', fontsize=12, pad=12)
axes[0].set_xlabel('Передбачений клас', fontsize=10)
axes[0].set_ylabel('Справжній клас',    fontsize=10)
axes[0].tick_params(axis='x', rotation=45)

# Нормалізована матриця (recall-view): cm_norm[i,j] = частка класу i → j
sns.heatmap(
    cm_norm, annot=True, fmt='.2f', cmap='Blues',
    xticklabels=class_names, yticklabels=class_names,
    ax=axes[1], linewidths=0.5, linecolor='lightgray',
    vmin=0.0, vmax=1.0,
)
axes[1].set_title('Нормалізована матриця похибок (recall-view)', fontsize=12, pad=12)
axes[1].set_xlabel('Передбачений клас', fontsize=10)
axes[1].set_ylabel('Справжній клас',    fontsize=10)
axes[1].tick_params(axis='x', rotation=45)

_save_and_show(fig, 'confusion_matrix.png')

# Топ-5 найпоширеніших помилок для аналізу (fear↔sad, angry↔neutral тощо)
_confusions = [
    (cm[i, j], class_names[i], class_names[j])
    for i in range(NUM_CLASSES)
    for j in range(NUM_CLASSES)
    if i != j
]
_confusions.sort(reverse=True)
print('\n  === Топ-5 помилкових класифікацій ===')
for _cnt, _true_cls, _pred_cls in _confusions[:5]:
    _share = cm_norm[class_names.index(_true_cls), class_names.index(_pred_cls)]
    print(f'  {_true_cls:<10} → {_pred_cls:<10} : '
          f'{_cnt:>4} зразків  ({_share * 100:.1f}% від класу {_true_cls})')

# ── §5.5 ROC-AUC One-vs-Rest ──────────────────────────────────────────────────
print('\n  ── §5.5 ROC-AUC (One-vs-Rest)...')
# Примітка: тут macro-AUC; метрика 'auc' у model.evaluate() — мікро-усереднена.

y_true_bin: np.ndarray = label_binarize(y_true, classes=list(range(NUM_CLASSES)))

fpr_dict:     dict = {}
tpr_dict:     dict = {}
roc_auc_dict: dict = {}
for _i in range(NUM_CLASSES):
    fpr_dict[_i], tpr_dict[_i], _ = roc_curve(
        y_true_bin[:, _i], y_pred_probs[:, _i]
    )
    roc_auc_dict[_i] = auc(fpr_dict[_i], tpr_dict[_i])

# Macro-average: інтерполяція по спільній сітці FPR + усереднення TPR
all_fpr  = np.unique(np.concatenate([fpr_dict[_i] for _i in range(NUM_CLASSES)]))
mean_tpr = np.zeros_like(all_fpr)
for _i in range(NUM_CLASSES):
    mean_tpr += np.interp(all_fpr, fpr_dict[_i], tpr_dict[_i])
mean_tpr  /= NUM_CLASSES
macro_auc: float = auc(all_fpr, mean_tpr)

# Якісна палітра ColorBrewer — 7 виразних кольорів
_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3',
           '#ff7f00', '#a65628', '#f781bf']

fig, ax = plt.subplots(figsize=(10, 8))
for _i, (_name, _color) in enumerate(zip(class_names, _colors)):
    ax.plot(fpr_dict[_i], tpr_dict[_i], color=_color, lw=2,
            label=f'{_name} (AUC = {roc_auc_dict[_i]:.3f})')

ax.plot(all_fpr, mean_tpr, 'k--', lw=3,
        label=f'Macro-average (AUC = {macro_auc:.3f})')
ax.plot([0, 1], [0, 1], color='gray', lw=1, linestyle=':',
        label='Випадковий класифікатор')

ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('Хибно-позитивна частка (FPR)', fontsize=12)
ax.set_ylabel('Правильно-позитивна частка (TPR)', fontsize=12)
ax.set_title('ROC-криві (One-vs-Rest), EfficientNetV2B0 / FER2013', fontsize=13)
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)

_save_and_show(fig, 'roc_curves.png')

# Таблиця AUC по класах у консолі
print('\n  === AUC по класах (sklearn OvR) ===')
for _i, _name in enumerate(class_names):
    print(f'  {_name:<10}: {roc_auc_dict[_i]:.4f}')
print(f'  {"Macro-avg":<10}: {macro_auc:.4f}')
print(f'  {"(mікро, µ)":<10}: {eval_auc:.4f}  ← model.evaluate()')


# ══════════════════════════════════════════════════════════════════════════════
# [5/5]  ПРИКЛАДИ ПЕРЕДБАЧЕНЬ  §5.6  +  ПІДСУМОК
# ══════════════════════════════════════════════════════════════════════════════
print('\n[5/5] Приклади передбачень...')


def показати_приклади_передбачень(n_per_class: int = 3) -> None:
    """
    Сітка n_per_class × n_classes зображень.
    Зелений підпис — правильне передбачення, червоний — помилкове.
    IMG_SIZE = 224 px, RGB (вхід EfficientNetV2B0).
    Використовує вже кешований test_ds — без повторного читання з диска.
    """
    n_cls = len(class_names)
    fig, axes = plt.subplots(
        n_per_class, n_cls,
        figsize=(n_cls * 2.5, n_per_class * 3.2),
    )
    fig.suptitle(
        'Приклади передбачень EfficientNetV2B0 / FER2013\n'
        '(зелений — правильно, червоний — помилково)',
        fontsize=11, fontweight='bold',
    )

    # Збираємо всі зображення та мітки одним проходом
    _imgs_list, _lbls_list = [], []
    for _imgs_b, _lbls_b in test_ds:
        _imgs_list.append(_imgs_b.numpy())
        _lbls_list.append(np.argmax(_lbls_b.numpy(), axis=1))
    all_images: np.ndarray = np.concatenate(_imgs_list, axis=0)
    all_labels: np.ndarray = np.concatenate(_lbls_list, axis=0)

    # Заголовки стовпців — назви класів
    for _ci in range(n_cls):
        axes[0, _ci].set_title(
            class_names[_ci], fontsize=9, fontweight='bold', pad=8,
        )

    for _ci in range(n_cls):
        # Перші n_per_class зразки даного справжнього класу
        _indices = np.where(all_labels == _ci)[0][:n_per_class]

        for _ri in range(n_per_class):
            _ax = axes[_ri, _ci]
            _ax.set_xticks([])
            _ax.set_yticks([])

            # Якщо клас має менше зразків — ховаємо підграфік
            if _ri >= len(_indices):
                _ax.axis('off')
                continue

            _idx = _indices[_ri]
            _img = all_images[_idx]

            # Нормалізація [0, 1] для коректного imshow
            # (EfficientNetV2B0 приймає [0, 255], нормалізує внутрішньо)
            _img_d = (_img - _img.min()) / (_img.max() - _img.min() + 1e-8)
            _ax.imshow(_img_d.astype('float32'))

            _pred    = y_pred[_idx]
            _true_c  = all_labels[_idx]
            _correct = (_pred == _true_c)
            _color   = 'green' if _correct else 'red'
            _label   = (f'Пер.: {class_names[_pred]}\n'
                        f'Сп.:  {class_names[_true_c]}')
            _ax.set_xlabel(_label, fontsize=7, color=_color, fontweight='bold')

    _save_and_show(fig, 'predictions_examples.png')


показати_приклади_передбачень(n_per_class=3)

# ── Підсумковий звіт ──────────────────────────────────────────────────────────
_w_avg   = report_dict.get('weighted avg', {})
_w_f1    = float(_w_avg.get('f1-score',  float('nan')))
_w_prec  = float(_w_avg.get('precision', float('nan')))
_w_rec   = float(_w_avg.get('recall',    float('nan')))
_correct = int(np.sum(y_pred == y_true))

print('\n' + '═' * 62)
print('  ПІДСУМОК — EfficientNetV2B0 / FER2013')
print('═' * 62)
print(f'  Модель          : {FINAL_H5_PATH.name}')
print(f'  Тестових зразків: {len(y_true)}')
print(f'  Середовище      : Windows 10 | Python 3.10 | TF 2.10.1')
print()
print('  model.evaluate() [loss, accuracy, AUC(мікро)]:')
print(f'    Loss            : {eval_loss:.4f}')
print(f'    Accuracy        : {eval_acc:.4f}  ({eval_acc * 100:.2f}%)')
print(f'    AUC (мікро, µ)  : {eval_auc:.4f}')
print()
print('  sklearn metrics:')
print(f'    Weighted Precision : {_w_prec:.4f}')
print(f'    Weighted Recall    : {_w_rec:.4f}')
print(f'    Weighted F1-score  : {_w_f1:.4f}')
print(f'    Macro-AUC (OvR)    : {macro_auc:.4f}')
print(f'    Правильних         : {_correct}/{len(y_true)}'
      f'  ({_correct / len(y_true) * 100:.2f}%)')
print()
print(f'  Файли → {OUT_DIR}/')
for _p in sorted(OUT_DIR.glob('*')):
    print(f'    {_p.name}')
print('═' * 62)
print('[DONE] Оцінку завершено успішно.')
