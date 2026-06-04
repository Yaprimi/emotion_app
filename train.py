# ─── Стандартна бібліотека ────────────────────────────────────────────────────
import os
import pathlib

# ─── Third-party ──────────────────────────────────────────────────────────────
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

# ─── TensorFlow / Keras ───────────────────────────────────────────────────────
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
)
from tensorflow.keras.metrics import AUC

# ══════════════════════════════════════════════════════════════════════════════
# 0-A.  GPU — динамічне виділення пам'яті (Windows / TF 2.10.1)
# ══════════════════════════════════════════════════════════════════════════════
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for _gpu in gpus:
        tf.config.experimental.set_memory_growth(_gpu, True)
    print(f'[GPU] Знайдено {len(gpus)} GPU(s), увімкнено memory growth.')
else:
    print('[GPU] GPU не знайдено — використовується CPU.')

# ══════════════════════════════════════════════════════════════════════════════
# 0-B.  ПОПЕРЕДЖЕННЯ: GPU compute capability 12.0 + TF 2.10.1
# ══════════════════════════════════════════════════════════════════════════════
print('[GPU] УВАГА: якщо GPU має compute capability 12.0 (RTX 40xx),')
print('      перший запуск може тривати 10–30 хв через PTX JIT-компіляцію.')
print('      Наступні запуски використовуватимуть кеш і стартуватимуть швидко.')

# ══════════════════════════════════════════════════════════════════════════════
# 1.  КОНФІГУРАЦІЯ
# ══════════════════════════════════════════════════════════════════════════════
_KR_DIR   = pathlib.Path(__file__).resolve().parent
TRAIN_DIR = _KR_DIR / "Data" / "train"
TEST_DIR  = _KR_DIR / "Data" / "test"

for _p in (TRAIN_DIR, TEST_DIR):
    if not _p.is_dir():
        raise FileNotFoundError(
            f"[ERROR] Папку не знайдено: {_p} - "
            "Переконайтесь, що структура KR/Data/train/ та KR/Data/test/ існує."
        )
print(f"[DATA] train : {TRAIN_DIR}")
print(f"[DATA] test  : {TEST_DIR}")

IMG_SIZE        = 224
BATCH_SIZE      = 128
NUM_CLASSES     = 7
SEED            = 42

EPOCHS_PHASE1   = 30
EPOCHS_PHASE2   = 50
LR_PHASE1       = 2e-3
LR_PHASE2       = 1e-5
UNFREEZE_LAYERS = 30

CHECKPOINT_PATH = 'best_model.h5'
FINAL_H5_PATH   = 'efficientnet_fer2013.h5'
SAVED_MODEL_DIR = os.path.join('saved_model', 'efficientnet_fer2013')

AUTOTUNE = tf.data.AUTOTUNE

EMOTION_LABELS = [
    'angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise',
]

# ══════════════════════════════════════════════════════════════════════════════
# 2.  ЗАВАНТАЖЕННЯ ДАТАСЕТУ ТА АСИНХРОННА АУГМЕНТАЦІЯ (tf.image)
# ══════════════════════════════════════════════════════════════════════════════
print('\n[1/6] Завантаження датасету...')

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.1,
    subset='training',
    seed=SEED,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode='rgb',
    label_mode='categorical',
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.1,
    subset='validation',
    seed=SEED,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode='rgb',
    label_mode='categorical',
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode='rgb',
    label_mode='categorical',
    shuffle=False,
)

# Нативна швидка аугментація без Keras шарів (обробляє батчі)
def fast_augment(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    # Динамічний розмір батчу для останнього неповного кроку в епосі
    batch_size = tf.shape(image)[0]
    
    # 1. Випадкове віддзеркалення
    image = tf.image.random_flip_left_right(image)
    
    # 2. Зміна контрасту
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    
    # 3. Альтернатива RandomTranslation (зсув):
    # Додаємо рамку 16px, а потім випадково вирізаємо оригінальний розмір 224x224
    image = tf.image.resize_with_crop_or_pad(image, IMG_SIZE + 16, IMG_SIZE + 16)
    image = tf.image.random_crop(image, size=[batch_size, IMG_SIZE, IMG_SIZE, 3])
    
    return image, label

# Збираємо пайплайн: 
# Читаємо з диска -> Кешуємо в RAM -> Швидко аугментуємо на CPU -> Префетч для GPU
train_ds = (
    train_ds
    .cache()
    .map(fast_augment, num_parallel_calls=AUTOTUNE)
    .prefetch(AUTOTUNE)
)

val_ds = val_ds.cache().prefetch(AUTOTUNE)
test_ds = test_ds.cache().prefetch(AUTOTUNE)

print('[1/6] Датасет завантажено.')


# ══════════════════════════════════════════════════════════════════════════════
# 3.  ВАГИ КЛАСІВ
# ══════════════════════════════════════════════════════════════════════════════
print('\n[2/6] Обчислення ваг класів...')

y_train_labels: np.ndarray = np.concatenate(
    [y.numpy().argmax(axis=1) for _, y in train_ds],
    axis=0,
)

class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.arange(NUM_CLASSES),
    y=y_train_labels,
)

class_weight_dict: dict[int, float] = {
    int(i): float(w)
    for i, w in enumerate(class_weights_array)
}

print('[2/6] Ваги класів:')
for idx, (cls, w) in enumerate(zip(EMOTION_LABELS, class_weights_array)):
    print(f'       {idx}: {cls:<10} → {w:.4f}')


# ══════════════════════════════════════════════════════════════════════════════
# 4.  ПОБУДОВА МОДЕЛІ (Без внутрішньої аугментації)
# ══════════════════════════════════════════════════════════════════════════════
print('\n[3/6] Побудова моделі (Фаза 1)...')

def build_model(num_classes: int = NUM_CLASSES) -> tf.keras.Model:
    base_model = EfficientNetV2B0(
        include_top=False,
        weights='imagenet',
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name='input_layer')
    
    # Дані надходять вже аугментовані через tf.data
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name='gap')(x)
    x = layers.Dense(256, activation='relu', name='dense_256')(x)
    x = layers.Dropout(0.5, name='dropout')(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='output_layer')(x)

    model = models.Model(inputs, outputs, name='efficientnetv2_fer2013')

    trainable_p     = sum(w.numpy().size for w in model.trainable_weights)
    non_trainable_p = sum(w.numpy().size for w in model.non_trainable_weights)
    print(f'   Тренованих параметрів:   {trainable_p:>10,}')
    print(f'   Нетренованих параметрів: {non_trainable_p:>10,}')
    return model


model = build_model()


# ══════════════════════════════════════════════════════════════════════════════
# 5.  ДОПОМІЖНІ ФУНКЦІЇ
# ══════════════════════════════════════════════════════════════════════════════
def compile_phase1(model: tf.keras.Model) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(LR_PHASE1)),
        loss='categorical_crossentropy',
        metrics=['accuracy', AUC(name='auc')],
    )
    print(f'   Компіляція Фази 1: lr={LR_PHASE1}')


def compile_phase2(model: tf.keras.Model) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(LR_PHASE2)),
        loss='categorical_crossentropy',
        metrics=['accuracy', AUC(name='auc')],
    )
    print(f'   Компіляція Фази 2: lr={LR_PHASE2}')


def unfreeze_top_layers(
    model: tf.keras.Model,
    num_layers: int = UNFREEZE_LAYERS,
) -> None:
    base_model = None
    for layer in model.layers:
        if 'efficientnetv2' in layer.name.lower() or isinstance(layer, tf.keras.Model):
            base_model = layer
            break

    if base_model is None:
        raise ValueError("[ERROR] Не вдалося автоматично знайти шар EfficientNetV2 у моделі.")

    base_model.trainable = True

    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False

    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    trainable_layers = sum(1 for la in base_model.layers if la.trainable)
    trainable_p      = sum(w.numpy().size for w in model.trainable_weights)
    print(f'   Розморожено {trainable_layers} шарів (BatchNorm заморожений).')
    print(f'   Тренованих параметрів (Фаза 2): {trainable_p:,}')


class SanitizeLogsCallback(tf.keras.callbacks.Callback):
    @staticmethod
    def _to_python(val):
        if hasattr(val, 'numpy'):
            val = val.numpy()
        if hasattr(val, 'item'):
            return val.item()
        if hasattr(val, 'tolist'):
            converted = val.tolist()
            if isinstance(converted, list) and len(converted) == 1:
                return converted[0]
            return converted
        return val

    def _sanitize(self, logs: dict) -> None:
        if not logs:
            return
        for key in list(logs.keys()):
            logs[key] = self._to_python(logs[key])

    def on_epoch_end(self, epoch, logs=None):
        self._sanitize(logs)

    def on_train_batch_end(self, batch, logs=None):
        self._sanitize(logs)

    def on_test_batch_end(self, batch, logs=None):
        self._sanitize(logs)


callbacks = [
    SanitizeLogsCallback(),
    ModelCheckpoint(
        filepath=CHECKPOINT_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1,
    ),
    EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1,
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1,
    ),
]


# ══════════════════════════════════════════════════════════════════════════════
# 6.  ФАЗА 1 — Навчання класифікаційної голови
# ══════════════════════════════════════════════════════════════════════════════
print('\n[4/6] Фаза 1: навчання класифікаційної голови...')
compile_phase1(model)

history_phase1 = model.fit(
    train_ds,
    epochs=EPOCHS_PHASE1,
    validation_data=val_ds,
    class_weight=class_weight_dict,
    callbacks=callbacks,
)


# ══════════════════════════════════════════════════════════════════════════════
# 7.  ФАЗА 2 — Fine-tuning
# ══════════════════════════════════════════════════════════════════════════════
print('\n[5/6] Фаза 2: fine-tuning...')

unfreeze_top_layers(model, num_layers=UNFREEZE_LAYERS)
compile_phase2(model)

history_phase2 = model.fit(
    train_ds,
    epochs=EPOCHS_PHASE2,
    validation_data=val_ds,
    class_weight=class_weight_dict,
    callbacks=callbacks,
)


# ══════════════════════════════════════════════════════════════════════════════
# 8.  ЗБЕРЕЖЕННЯ МОДЕЛІ
# ══════════════════════════════════════════════════════════════════════════════
print('\n[6/6] Збереження моделі...')

model.save(FINAL_H5_PATH)
print(f'[OK] HDF5 збережено: {FINAL_H5_PATH}')

os.makedirs(SAVED_MODEL_DIR, exist_ok=True)
model.save(SAVED_MODEL_DIR)
print(f'[OK] SavedModel збережено: {SAVED_MODEL_DIR}')

loaded_model = tf.keras.models.load_model(FINAL_H5_PATH)
print('[OK] Верифікація: модель завантажена успішно.')


# ══════════════════════════════════════════════════════════════════════════════
# 9.  ОЦІНКА НА ТЕСТОВІЙ ВИБІРЦІ
# ══════════════════════════════════════════════════════════════════════════════
print('\n── Оцінка на тестовій вибірці ──')
test_loss, test_acc, test_auc = loaded_model.evaluate(test_ds, verbose=1)
print(f'   Loss     : {test_loss:.4f}')
print(f'   Accuracy : {test_acc:.4f}')
print(f'   AUC      : {test_auc:.4f}')

print('\n[DONE] Навчання завершено успішно.')