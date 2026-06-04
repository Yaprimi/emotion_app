# ─── Стандартні та сторонні бібліотеки ────────────────────────────────────────
import numpy as np
from PIL import Image
import streamlit as st
import plotly.graph_objects as go
import tensorflow as tf

# ══════════════════════════════════════════════════════════════════════════════
# КОНСТАНТИ
# ══════════════════════════════════════════════════════════════════════════════

# Назви класів у порядку, що відповідає виходу моделі
# (відповідає EMOTION_LABELS у train.py)
CLASS_NAMES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Відповідні емодзі для кожного класу
CLASS_EMOJIS = {
    'angry':    '\U0001F620',
    'disgust':  '\U0001F922',
    'fear':     '\U0001F628',
    'happy':    '\U0001F60A',
    'neutral':  '\U0001F610',
    'sad':      '\U0001F622',
    'surprise': '\U0001F632',
}

# Файл моделі — найкращий checkpoint, збережений ModelCheckpoint у train.py
MODEL_PATH = 'best_model.h5'


# ══════════════════════════════════════════════════════════════════════════════
# ЗАВАНТАЖЕННЯ МОДЕЛІ
# ══════════════════════════════════════════════════════════════════════════════

@st.experimental_singleton
def load_model():
    """
    Завантаження моделі Keras з диску.

    Декоратор @st.experimental_singleton (Streamlit 1.11.0) є аналогом
    @st.cache_resource, доданого у Streamlit >= 1.18.0. Він гарантує
    одноразове завантаження моделі на сесію — повторні виклики повертають
    той самий об'єкт із пам'яті без повторного читання файлу.

    Returns:
        Завантажена модель або None у разі помилки.
    """
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# ФУНКЦІЇ ОБРОБКИ
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Препроцесинг PIL-зображення для EfficientNetV2B0.

    ВАЖЛИВО — відмінність від EfficientNetB0:
    EfficientNetV2B0 ініціалізується з include_preprocessing=True
    за замовчуванням. Це означає, що до графа моделі включено вбудований
    шар Rescaling, який нормалізує пікселі з [0, 255] до внутрішнього
    діапазону. Під час навчання (train.py) image_dataset_from_directory
    подає пікселі саме у діапазоні [0, 255] — без додаткової нормалізації.
    Тому в застосунку явний виклик efficientnet_v2.preprocess_input()
    є ПОМИЛКОЮ: він призведе до подвійної нормалізації та суттєвого
    погіршення точності.

    Args:
        image: Вхідне PIL-зображення довільного розміру та режиму кольору.

    Returns:
        Масив numpy форми (1, 224, 224, 3), dtype=float32,
        зі значеннями пікселів у діапазоні [0, 255].
    """
    # Конвертація у RGB (підтримка RGBA, L — відтінків сірого тощо)
    image = image.convert('RGB')
    # Масштабування до вхідного розміру моделі (IMG_SIZE=224 у train.py)
    image = image.resize((224, 224))
    # Перетворення PIL Image -> numpy array зі значеннями [0, 255]
    img_array = np.array(image, dtype=np.float32)
    # Додавання вимірювання пакету: (H, W, C) -> (1, H, W, C)
    img_array = np.expand_dims(img_array, axis=0)
    # Нормалізація НЕ виконується тут — вона є частиною графа моделі
    return img_array


def predict_emotion(model, img_array: np.ndarray):
    """
    Виконання передбачення та декодування результату.

    Args:
        model:     Завантажена модель Keras.
        img_array: Попередньо оброблений масив зображення (1, 224, 224, 3).

    Returns:
        Кортеж (probabilities, predicted_class, confidence):
            probabilities   — масив float32 довжиною 7 (softmax-виходи);
            predicted_class — рядок з назвою емоції;
            confidence      — відсоток впевненості (0.0–100.0).
    """
    # Отримання вектора ймовірностей softmax
    probabilities = model.predict(img_array, verbose=0)[0]
    # Індекс класу з найвищою ймовірністю
    predicted_idx = int(np.argmax(probabilities))
    predicted_class = CLASS_NAMES[predicted_idx]
    confidence = float(probabilities[predicted_idx]) * 100
    return probabilities, predicted_class, confidence


def build_bar_chart(probabilities: np.ndarray) -> go.Figure:
    """
    Побудова горизонтального стовпчастого графіка Plotly.

    Стовпець з найвищою ймовірністю виділяється червоним кольором,
    решта — синім.

    Args:
        probabilities: Масив ймовірностей для 7 класів.

    Returns:
        Об'єкт plotly.graph_objects.Figure.
    """
    labels = [f"{CLASS_EMOJIS[c]} {c}" for c in CLASS_NAMES]
    values = [round(float(p) * 100, 2) for p in probabilities]
    max_val = max(values)

    # Лідируючий клас — червоний (#FF4B4B), решта — синій (#6C8EBF)
    colors = ['#FF4B4B' if v == max_val else '#6C8EBF' for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation='h',
            marker_color=colors,
            text=[f'{v:.1f}%' for v in values],
            textposition='outside',
        )
    )
    fig.update_layout(
        xaxis=dict(range=[0, 115], title='Ймовірність (%)'),
        yaxis=dict(autorange='reversed'),
        height=300,
        margin=dict(l=10, r=30, t=10, b=30),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    return fig


def build_top3_table(probabilities: np.ndarray) -> list:
    """
    Формування таблиці топ-3 передбачень.

    Args:
        probabilities: Масив ймовірностей для 7 класів.

    Returns:
        Список із 3 словників для передачі у st.table().
    """
    # Індекси трьох найвищих ймовірностей у спадному порядку
    sorted_indices = np.argsort(probabilities)[::-1][:3]
    rows = []
    for rank, idx in enumerate(sorted_indices, start=1):
        emotion = CLASS_NAMES[idx]
        rows.append({
            'Місце':       f'#{rank}',
            'Емоція':      f'{CLASS_EMOJIS[emotion]} {emotion}',
            'Ймовірність': f'{probabilities[idx] * 100:.2f}%',
        })
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# КОНФІГУРАЦІЯ СТОРІНКИ
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title='Розпізнавання емоцій',
    page_icon='\U0001F60A',
    layout='wide',
)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.title('\U0001F3AD Розпізнавання емоцій')
    st.markdown('---')
    st.markdown(
        'Застосунок визначає **емоцію на обличчі** людини '
        'за завантаженим фотозображенням за допомогою '
        'нейронної мережі **EfficientNetV2B0**.'
    )
    st.markdown('---')
    st.subheader('\u2139\uFE0F Інформація про модель')
    st.markdown(
        '- **Архітектура:** EfficientNetV2B0\n'
        '- **Кількість класів:** 7\n'
        '- **Розмір входу:** 224 \u00d7 224 px\n'
        '- **Фреймворк:** TensorFlow 2.10.1 / Keras\n'
        '- **ОС:** Windows 10 \u00b7 Python 3.10'
    )
    st.markdown('---')
    st.caption(
        'Класи: angry \U0001F620 \u00b7 disgust \U0001F922 \u00b7 '
        'fear \U0001F628 \u00b7 happy \U0001F60A \u00b7 '
        'neutral \U0001F610 \u00b7 sad \U0001F622 \u00b7 surprise \U0001F632'
    )

# ══════════════════════════════════════════════════════════════════════════════
# ЗАВАНТАЖЕННЯ МОДЕЛІ
# ══════════════════════════════════════════════════════════════════════════════

st.header('\U0001F4F7 Аналіз емоцій на обличчі')

model = load_model()

if model is None:
    st.error(
        f'\u274C Модель не знайдена. '
        f'Переконайтеся, що файл **`{MODEL_PATH}`** '
        f'розміщено в папці застосунку поряд з `app.py`.'
    )
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# ЗАВАНТАЖЕННЯ ЗОБРАЖЕННЯ
# ══════════════════════════════════════════════════════════════════════════════

uploaded_file = st.file_uploader(
    label='Оберіть зображення обличчя (JPG, JPEG, PNG)',
    type=['jpg', 'jpeg', 'png'],
    help='Завантажте чітке фронтальне фото для найкращого результату.',
)

if uploaded_file is None:
    st.info('\u2b06\uFE0F Будь ласка, завантажте зображення, щоб отримати результат.')
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# ПРЕПРОЦЕСИНГ ТА ПЕРЕДБАЧЕННЯ
# ══════════════════════════════════════════════════════════════════════════════

image = Image.open(uploaded_file)
img_array = preprocess_image(image)

# Передбачення обгорнуто у try/except для обробки runtime-помилок моделі
try:
    probabilities, predicted_class, confidence = predict_emotion(model, img_array)
except Exception as exc:
    st.error(f'\u274C Помилка під час аналізу зображення: {exc}')
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# ВІДОБРАЖЕННЯ РЕЗУЛЬТАТІВ — 2 КОЛОНКИ
# ══════════════════════════════════════════════════════════════════════════════

col_img, col_result = st.columns([1, 1])

with col_img:
    st.subheader('Завантажене зображення')
    # use_column_width — коректний параметр у Streamlit 1.11.0
    # (use_container_width з'явився лише у Streamlit >= 1.20.0)
    st.image(image, use_column_width=True)

with col_result:
    st.subheader('Результат аналізу')

    emoji = CLASS_EMOJIS[predicted_class]

    # Великий емодзі по центру колонки через inline CSS
    st.markdown(
        f"<div style='text-align: center; font-size: 80px; "
        f"margin-bottom: 16px;'>{emoji}</div>",
        unsafe_allow_html=True,
    )

    # st.metric доступний з Streamlit >= 0.88.0
    st.metric(
        label='Виявлена емоція',
        value=predicted_class.upper(),
        delta=f'Впевненість: {confidence:.1f}%',
    )

# ══════════════════════════════════════════════════════════════════════════════
# ГРАФІК РОЗПОДІЛУ ЙМОВІРНОСТЕЙ
# ══════════════════════════════════════════════════════════════════════════════

st.markdown('---')
st.subheader('\U0001F4CA Розподіл ймовірностей по класах')

fig = build_bar_chart(probabilities)
st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# ТОП-3 ПЕРЕДБАЧЕННЯ
# ══════════════════════════════════════════════════════════════════════════════

st.subheader('\U0001F3C6 Топ-3 передбачення')
top3 = build_top3_table(probabilities)
st.table(top3)
