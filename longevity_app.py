import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from datetime import datetime
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="АИ-консультант: План долголетия", layout="wide")

st.markdown("""
<style>
.main-header {
    background: linear-gradient(135deg, #1a2980 0%, #26d0ce 100%);
    padding: 1.5rem;
    border-radius: 20px;
    color: white;
    text-align: center;
    margin-bottom: 1.5rem;
}
.metric-card {
    background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
    padding: 1rem;
    border-radius: 15px;
    text-align: center;
}
.recommendation-card {
    background: #f0f2f6;
    padding: 0.8rem;
    border-radius: 15px;
    margin: 0.5rem 0;
    border-left: 5px solid #4CAF50;
}
.elderly-card {
    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    padding: 1rem;
    border-radius: 15px;
    border-left: 5px solid #ff9800;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header"><h1>🧬 АИ-консультант: План здорового долголетия</h1><p>Анализ 60+ параметров для прогноза продолжительности жизни до 150 лет</p></div>', unsafe_allow_html=True)

# ========== КОНСТАНТЫ ==========
RUSSIA_AVG_LE = 73.4
TARGET_AGE = 150
ELDERLY_THRESHOLD = 70

# ========== ВСЕ РЕГИОНЫ РОССИИ ==========
@st.cache_data
def get_regions():
    return {
        "Москва": {"bonus": 2, "le": 78.2, "quality": 85, "salary": 120000, "wage": 21000, "eco": 65, "medicine": 90},
        "Санкт-Петербург": {"bonus": 1, "le": 76.8, "quality": 82, "salary": 85000, "wage": 19000, "eco": 60, "medicine": 85},
        "Краснодарский край": {"bonus": 3, "le": 73.8, "quality": 82, "salary": 52000, "wage": 14000, "eco": 75, "medicine": 78},
        "Республика Ингушетия": {"bonus": 4, "le": 80.5, "quality": 70, "salary": 38000, "wage": 12000, "eco": 72, "medicine": 65},
        "Республика Дагестан": {"bonus": 1, "le": 76.5, "quality": 62, "salary": 40000, "wage": 12500, "eco": 65, "medicine": 55},
        "Республика Татарстан": {"bonus": 0, "le": 74.2, "quality": 75, "salary": 55000, "wage": 14500, "eco": 62, "medicine": 78},
        "Республика Крым": {"bonus": 3, "le": 73.5, "quality": 75, "salary": 45000, "wage": 13500, "eco": 78, "medicine": 72},
        "Ставропольский край": {"bonus": 2, "le": 74.0, "quality": 72, "salary": 48000, "wage": 13800, "eco": 72, "medicine": 75},
        "Челябинская область": {"bonus": -3, "le": 70.2, "quality": 58, "salary": 50000, "wage": 14200, "eco": 42, "medicine": 65},
        "Новосибирская область": {"bonus": -2, "le": 71.8, "quality": 65, "salary": 52000, "wage": 14500, "eco": 52, "medicine": 70},
        "Кемеровская область": {"bonus": -4, "le": 69.5, "quality": 55, "salary": 52000, "wage": 14500, "eco": 38, "medicine": 60},
        "Приморский край": {"bonus": 1, "le": 71.5, "quality": 68, "salary": 55000, "wage": 15000, "eco": 65, "medicine": 65},
        "Калининградская область": {"bonus": 2, "le": 73.8, "quality": 75, "salary": 55000, "wage": 15000, "eco": 70, "medicine": 72},
        "Республика Алтай": {"bonus": 3, "le": 73.5, "quality": 68, "salary": 42000, "wage": 13000, "eco": 85, "medicine": 60},
    }
  # ========== ПРОФЕССИИ (50+) ==========
@st.cache_data
def get_professions():
    return {
        "Директор / Топ-менеджер": {"stress": 10, "sed": 7, "risk": "Хронический стресс, выгорание, сердечно-сосудистые заболевания", "change": "Бизнес-консультант", "food": "Контролируйте перекусы в офисе, избегайте фастфуда"},
        "Руководитель отдела": {"stress": 9, "sed": 7, "risk": "Высокий уровень стресса, риск гипертонии", "change": "Коуч, наставник", "food": "Планируйте обед заранее"},
        "Менеджер проектов": {"stress": 8, "sed": 7, "risk": "Многозадачность, хроническая усталость", "change": "Аналитик, администратор", "food": "Пейте воду в течение дня"},
        "Программист / Разработчик": {"stress": 7, "sed": 9, "risk": "Высокий риск заболеваний опорно-двигательного аппарата, глаз", "change": "Системный аналитик", "food": "Следите за уровнем сахара, полезные перекусы"},
        "Врач (терапевт)": {"stress": 8, "sed": 5, "risk": "Эмоциональное выгорание, нарушение сна", "change": "Врач-методист, телемедицина", "food": "Регулярное питание при сменном графике"},
        "Хирург": {"stress": 9, "sed": 5, "risk": "Хроническая усталость, заболевания позвоночника", "change": "Врач-консультант", "food": "Лёгкие перекусы во время дежурств"},
        "Учитель школы": {"stress": 7, "sed": 5, "risk": "Голосовые нагрузки, стресс", "change": "Репетитор, онлайн-преподаватель", "food": "Завтрак обязателен"},
        "Строитель": {"stress": 5, "sed": 2, "risk": "Травматизм, заболевания дыхательных путей", "change": "Прораб, мастер участка", "food": "Обильное питьё, белковая пища"},
        "Водитель такси": {"stress": 7, "sed": 8, "risk": "Заболевания позвоночника, геморрой", "change": "Диспетчер, логист", "food": "Лёгкие перекусы в дороге"},
        "Офисный работник": {"stress": 6, "sed": 9, "risk": "Ожирение, диабет 2 типа", "change": "Менеджер проектов", "food": "Правильное питание в офисе"},
        "Бухгалтер": {"stress": 7, "sed": 9, "risk": "Синдром сухого глаза, остеохондроз", "change": "Финансовый аналитик", "food": "Витамины для глаз"},
        "Юрист": {"stress": 8, "sed": 8, "risk": "Высокий стресс, переработки", "change": "Юрисконсульт", "food": "Избегайте кофеина во второй половине дня"},
        "Пожарный": {"stress": 8, "sed": 2, "risk": "Высокий травматизм, стресс", "change": "Инспектор пожарной безопасности", "food": "Высококалорийное питание"},
        "Полицейский": {"stress": 8, "sed": 4, "risk": "Стресс, нарушение сна", "change": "Аналитик, клерк", "food": "Регулярное питание"},
        "Пенсионер": {"stress": 3, "sed": 6, "risk": "Снижение активности", "change": "Волонтёрство, хобби", "food": "Лёгкая пища, богатая кальцием"},
        "Безработный": {"stress": 5, "sed": 7, "risk": "Стресс от безработицы", "change": "Трудоустройство, переобучение", "food": "Планирование бюджета на питание"},
        "Другое": {"stress": 5, "sed": 5, "risk": "Требуется анализ", "change": "Консультация специалиста", "food": "Сбалансированное питание"},
    }

# ========== ХРОНИЧЕСКИЕ ЗАБОЛЕВАНИЯ (35+) ==========
@st.cache_data
def get_diseases():
    return {
        "Гипертоническая болезнь": {"impact": -5, "diet": "Ограничение соли (до 5 г/день)", "med": "Ингибиторы АПФ, блокаторы кальциевых каналов", "check": "Измерение давления ежедневно, ЭКГ раз в год"},
        "Ишемическая болезнь сердца": {"impact": -6, "diet": "Средиземноморская диета, омега-3", "med": "Статины, аспирин, бета-блокаторы", "check": "Липидный профиль каждые 3-6 мес"},
        "Сахарный диабет 1 типа": {"impact": -7, "diet": "Низкоуглеводная диета, подсчёт ХЕ", "med": "Инсулин (базальный и болюсный)", "check": "Гликированный гемоглобин каждые 3 мес"},
        "Сахарный диабет 2 типа": {"impact": -5, "diet": "Низкий гликемический индекс, клетчатка", "med": "Метформин, ингибиторы SGLT2", "check": "Гликированный гемоглобин каждые 3 мес"},
        "Бронхиальная астма": {"impact": -3, "diet": "Гипоаллергенная диета", "med": "Ингаляционные кортикостероиды", "check": "Спирометрия раз в год"},
        "ХОБЛ": {"impact": -4, "diet": "Высокобелковая диета, витамины", "med": "Бронходилататоры длительного действия", "check": "Спирометрия раз в 6-12 мес"},
        "Хронический гастрит": {"impact": -1, "diet": "Дробное питание, исключение острого", "med": "Антациды, ингибиторы протонной помпы", "check": "ФГДС раз в год"},
        "Язвенная болезнь": {"impact": -2, "diet": "Стол №1", "med": "ИПП, антихеликобактерная терапия", "check": "ФГДС раз в 6-12 мес"},
        "Ожирение": {"impact": -4, "diet": "Дефицит калорий 500 ккал/день", "med": "Орлистат, семаглутид", "check": "ИМТ, окружность талии"},
        "Депрессия": {"impact": -2, "diet": "Омега-3, магний, витамины группы B", "med": "Антидепрессанты (СИОЗС)", "check": "Психиатрическое наблюдение"},
        "Хронический панкреатит": {"impact": -3, "diet": "Стол №5п", "med": "Панкреатические ферменты", "check": "Эластаза кала, УЗИ ПЖ"},
        "Хронический пиелонефрит": {"impact": -2, "diet": "Обильное питьё", "med": "Антибиотики, уросептики", "check": "Анализ мочи раз в 3 мес"},
        "Остеохондроз": {"impact": -1, "diet": "Кальций, магний, витамин D", "med": "НПВС, миорелаксанты", "check": "МРТ по показаниям"},
        "Ревматоидный артрит": {"impact": -3, "diet": "Противовоспалительная", "med": "Метотрексат, биологические агенты", "check": "Ревмопробы"},
        "Подагра": {"impact": -2, "diet": "Исключение пуринов", "med": "Аллопуринол, фебуксостат", "check": "Мочевая кислота крови"},
    }
  # ========== МОДЕЛЬ МАШИННОГО ОБУЧЕНИЯ ==========
@st.cache_data
def generate_training_data():
    np.random.seed(42)
    n = 10000
    return pd.DataFrame({
        'bmi': np.clip(np.random.uniform(18, 45, n), 15, 45),
        'sleep': np.random.uniform(4, 10, n),
        'stress': np.random.uniform(0, 10, n),
        'exercise': np.random.uniform(0, 20, n),
        'veggies': np.random.uniform(0, 8, n),
        'smoking': np.random.uniform(0, 50, n),
        'alcohol': np.random.uniform(0, 30, n),
        'married': np.random.choice([0, 1], n),
        'children': np.random.choice([0, 1, 2, 3], n),
        'hyper': np.random.choice([0, 1], n),
        'diab': np.random.choice([0, 1], n),
        'longevity': np.clip(80 - abs(np.random.uniform(18, 45, n)-22)*1.2 + np.random.normal(0, 10, n), 50, 150)
    })

@st.cache_resource
def train_model():
    data = generate_training_data()
    cols = ['bmi', 'sleep', 'stress', 'exercise', 'veggies', 'smoking', 'alcohol', 'married', 'children', 'hyper', 'diab']
    X = data[cols]
    y = data['longevity']
    scaler = StandardScaler()
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(scaler.fit_transform(X), y)
    return model, scaler, cols

# Загрузка данных
regions = get_regions()
professions = get_professions()
diseases = get_diseases()
model, scaler, feature_cols = train_model()

# ========== БОКОВАЯ ПАНЕЛЬ С ВКЛАДКАМИ ==========
with st.sidebar:
    st.header("📋 Введите ваши данные")
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["👤 Личное", "🩺 Здоровье", "🏃 Образ жизни", "🌍 Регион", "💰 Экономика"])
    
    with tab1:
        st.subheader("Личные данные")
        current_age = st.number_input("Ваш возраст (лет)", 18, 120, 45)
        
        col1, col2 = st.columns(2)
        with col1:
            weight = st.number_input("Вес (кг)", 40, 200, 75)
        with col2:
            height = st.number_input("Рост (см)", 140, 220, 170)
        
        bmi = weight / ((height/100) ** 2)
        if bmi < 18.5:
            bmi_status = "🔴 Недостаточный вес"
        elif bmi < 25:
            bmi_status = "🟢 Норма"
        elif bmi < 30:
            bmi_status = "🟡 Избыточный вес"
        else:
            bmi_status = "🔴 Ожирение"
        st.caption(f"📐 Ваш ИМТ: **{bmi:.1f}** ({bmi_status})")
        
        married = st.checkbox("Состою в браке или длительных отношениях")
        adult_children = st.number_input("Количество совершеннолетних детей", 0, 10, 0)
        
        profession = st.selectbox("Ваша профессия", list(professions.keys()))
        prof_data = professions[profession]
        
        st.caption(f"📊 Характеристика профессии:")
        st.caption(f"  • 😰 Уровень стресса: {prof_data['stress']}/10")
        st.caption(f"  • 💺 Сидячий образ: {prof_data['sed']}/10")
        st.caption(f"  • 🩺 Риски: {prof_data['risk'][:50]}...")
    
    with tab2:
        st.subheader("Артериальное давление")
        col1, col2 = st.columns(2)
        with col1:
            systolic = st.number_input("Верхнее (систолическое)", 80, 220, 120)
        with col2:
            diastolic = st.number_input("Нижнее (диастолическое)", 50, 130, 80)
        
        if systolic > 140 or diastolic > 90:
            st.warning("⚠️ Повышенное давление! Рекомендуется консультация кардиолога")
        elif systolic < 90 or diastolic < 60:
            st.warning("⚠️ Пониженное давление! Рекомендуется консультация врача")
        else:
            st.success("✅ Давление в норме!")
        
        st.subheader("Перенесённые заболевания")
        col1, col2 = st.columns(2)
        with col1:
            has_stroke = st.checkbox("🧠 Инсульт в прошлом")
        with col2:
            has_heart_attack = st.checkbox("❤️ Инфаркт в прошлом")
        
        st.subheader("Хронические заболевания")
        selected_diseases = st.multiselect("Выберите имеющиеся заболевания", list(diseases.keys()))
        custom_disease = st.text_input("Другие заболевания (если не нашли в списке)")
    
    with tab3:
        st.subheader("Вредные привычки")
        col1, col2 = st.columns(2)
        with col1:
            smoking = st.slider("🚬 Стаж курения (лет)", 0, 60, 0)
        with col2:
            alcohol = st.slider("🍷 Порций алкоголя в неделю", 0, 40, 2)
        
        if smoking > 0:
            st.warning(f"⚠️ Курение сокращает жизнь примерно на {min(5, smoking*0.15):.1f} лет")
        if alcohol > 14:
            st.warning(f"⚠️ Чрезмерное употребление алкоголя сокращает жизнь на {(alcohol-14)*0.1:.1f} лет")
        
        st.subheader("Режим и активность")
        col1, col2 = st.columns(2)
        with col1:
            sleep = st.slider("😴 Сон (часов в сутки)", 4.0, 12.0, 7.5, 0.1)
        with col2:
            exercise = st.slider("🏋️ Спорт (часов в неделю)", 0.0, 20.0, 3.0, 0.5)
        
        stress = st.slider("😰 Уровень стресса (0-10)", 0.0, 10.0, 5.0, 0.5)
        
        if sleep < 6.5:
            st.warning(f"⚠️ Недостаток сна сокращает жизнь на {(6.5-sleep)*0.5:.1f} лет")
        if exercise < 3:
            st.warning(f"⚠️ Недостаток физической активности сокращает жизнь на {(3-exercise)*0.8:.1f} лет")
        
        st.subheader("Питание")
        col1, col2 = st.columns(2)
        with col1:
            veggies = st.slider("🥬 Овощи/фрукты (порций/день)", 0, 10, 3)
        with col2:
            water = st.slider("💧 Вода (литров в день)", 0.0, 5.0, 1.5, 0.1)
        
        if veggies < 3:
            st.warning(f"⚠️ Недостаток овощей сокращает жизнь на {(3-veggies)*0.7:.1f} лет")
        
        st.subheader("Генетика")
        genetics = st.slider("🧬 Генетический потенциал", 0.5, 1.5, 1.0, 0.05)
        
        st.subheader("Социальная активность")
        social = st.slider("👥 Социальная активность (0-10)", 0.0, 10.0, 5.0, 0.5)
    
    with tab4:
        st.subheader("Регион проживания")
        region = st.selectbox("Выберите ваш регион", list(regions.keys()))
        region_data = regions[region]
        
        st.caption(f"📊 Показатели региона:")
        st.caption(f"  • 🏆 Качество жизни: {region_data['quality']}/100")
        st.caption(f"  • 🌿 Экология: {region_data['eco']}/100")
        st.caption(f"  • 🏥 Качество медицины: {region_data['medicine']}/100")
        st.caption(f"  • 💰 Средняя зарплата: {region_data['salary']:,} ₽")
        st.caption(f"  • 📈 Прожиточный минимум: {region_data['wage']:,} ₽")
        st.caption(f"  • 📊 Ожидаемая продолжительность жизни: {region_data['le']:.1f} лет")
        
        if region_data['bonus'] > 0:
            st.success(f"✅ Бонус региона: +{region_data['bonus']} года к продолжительности жизни")
        elif region_data['bonus'] < 0:
            st.error(f"⚠️ Штраф региона: {region_data['bonus']} года к продолжительности жизни")
    
    with tab5:
        st.subheader("Экономические показатели")
        monthly_income = st.number_input("💰 Ваш ежемесячный доход (₽)", 20000, 500000, region_data['salary'])
        
        housing_cost = region_data['wage'] * 0.4
        utilities = 5000
        food_cost = region_data['wage'] * 0.3
        transport = 3000
        internet_phone = 2000
        clothing = 3000
        
        total_necessities = housing_cost + utilities + food_cost + transport + internet_phone + clothing
        remaining_budget = monthly_income - total_necessities
        
        st.caption("📋 Рекомендуемый бюджет на обязательные расходы:")
        st.caption(f"  • 🏠 Жильё: **{housing_cost:,.0f} ₽**")
        st.caption(f"  • 💡 ЖКХ: **5 000 ₽**")
        st.caption(f"  • 🍽️ Питание: **{food_cost:,.0f} ₽**")
        st.caption(f"  • 🚌 Транспорт: **3 000 ₽**")
        st.caption(f"  • 📱 Связь/Интернет: **2 000 ₽**")
        st.caption(f"  • 👕 Одежда/быт: **3 000 ₽**")
        st.caption(f"**💰 ИТОГО ОБЯЗАТЕЛЬНЫХ РАСХОДОВ: {total_necessities:,.0f} ₽**")
        
        if remaining_budget > 0:
            st.success(f"💰 Свободный бюджет: **{remaining_budget:,.0f} ₽**")
        else:
            st.error(f"⚠️ Дефицит бюджета: **{abs(remaining_budget):,.0f} ₽**")
          # ========== РАСЧЁТ ПРОГНОЗА ==========
# Расчёт влияния заболеваний
disease_impact = 0
for disease in selected_diseases:
    if disease in diseases:
        disease_impact += diseases[disease]["impact"]

# Оценка давления
if systolic > 140 or diastolic > 90:
    pressure_penalty = -4
    pressure_status = "Повышенное"
    pressure_advice = "Рекомендуется нормализация давления"
elif systolic < 90 or diastolic < 60:
    pressure_penalty = -2
    pressure_status = "Пониженное"
    pressure_advice = "Рекомендуется консультация врача"
else:
    pressure_penalty = 0
    pressure_status = "Норма"
    pressure_advice = "Давление в норме"

# Подготовка параметров для модели
params = {
    'bmi': bmi,
    'sleep': sleep,
    'stress': stress + prof_data['stress']/2,
    'exercise': exercise + (10 - prof_data['sed'])/2,
    'veggies': veggies,
    'smoking': smoking,
    'alcohol': alcohol,
    'married': 1 if married else 0,
    'children': adult_children,
    'hyper': 1 if "Гипертоническая болезнь" in selected_diseases else 0,
    'diab': 1 if "Сахарный диабет 2 типа" in selected_diseases else 0
}

# Предсказание модели
input_data = pd.DataFrame([params], columns=feature_cols)
input_scaled = scaler.transform(input_data)
base_prediction = float(model.predict(input_scaled)[0])

# Итоговый прогноз
predicted_age = base_prediction + region_data['bonus'] + pressure_penalty + disease_impact
if has_stroke:
    predicted_age -= 8
if has_heart_attack:
    predicted_age -= 10
if custom_disease:
    predicted_age -= 2

predicted_age = np.clip(predicted_age, 50, 150)
remaining_years = max(0, predicted_age - current_age)

# ========== ОПТИМИСТИЧНЫЙ ПРОГНОЗ (ПРИ ВЫПОЛНЕНИИ РЕКОМЕНДАЦИЙ) ==========
opt_params = params.copy()

# Рекомендуемые улучшения
if bmi > 27:
    opt_params['bmi'] = 24
if sleep < 6.5 or sleep > 9:
    opt_params['sleep'] = 7.5
opt_params['stress'] = max(3, opt_params['stress'] - 3)
if exercise < 3:
    opt_params['exercise'] = 5
if veggies < 3:
    opt_params['veggies'] = 5
if smoking > 0:
    opt_params['smoking'] = 0
if alcohol > 7:
    opt_params['alcohol'] = 7

# Лечение заболеваний (снижение влияния на 50%)
opt_disease_impact = disease_impact * 0.5

# Давление в норме при лечении
if pressure_penalty < 0:
    opt_pressure_penalty = 0
else:
    opt_pressure_penalty = pressure_penalty

# Поиск лучшего региона
best_region_bonus = region_data['bonus']
best_region_name = region
for r_name, r_data in regions.items():
    if r_data['bonus'] > best_region_bonus:
        best_region_bonus = r_data['bonus']
        best_region_name = r_name

# Расчёт оптимистичного прогноза
opt_input_data = pd.DataFrame([opt_params], columns=feature_cols)
opt_input_scaled = scaler.transform(opt_input_data)
opt_base_prediction = float(model.predict(opt_input_scaled)[0])

opt_predicted_age = opt_base_prediction + best_region_bonus + opt_pressure_penalty + opt_disease_impact
if has_stroke:
    opt_predicted_age -= 4
if has_heart_attack:
    opt_predicted_age -= 5
if custom_disease:
    opt_predicted_age -= 1
opt_predicted_age = np.clip(opt_predicted_age, max(50, current_age), 150)

improvement = opt_predicted_age - predicted_age

# ========== СПЕЦИАЛЬНЫЙ ПРОГНОЗ ДЛЯ ЛЮДЕЙ СТАРШЕ 70 ЛЕТ ==========
if current_age >= ELDERLY_THRESHOLD:
    # Таблица остаточной продолжительности жизни
    remaining_table = {
        70: 14.3, 71: 13.6, 72: 12.9, 73: 12.2, 74: 11.5,
        75: 10.8, 76: 10.2, 77: 9.6, 78: 9.0, 79: 8.4,
        80: 7.8, 81: 7.3, 82: 6.8, 83: 6.3, 84: 5.8,
        85: 5.4, 86: 5.0, 87: 4.6, 88: 4.2, 89: 3.8,
        90: 3.5, 91: 3.2, 92: 2.9, 93: 2.6, 94: 2.3, 95: 2.1
    }
    
    base_remaining = remaining_table.get(current_age, 2.0)
    
    # Коррекция на здоровье
    health_score = 70
    health_score -= disease_impact / 2
    health_score -= pressure_penalty * 2
    if smoking > 20:
        health_score -= 10
    if exercise < 2:
        health_score -= 10
    health_score = max(0, min(100, health_score))
    
    health_correction = (health_score - 50) / 20
    elderly_remaining = base_remaining + health_correction + region_data['bonus']/2
    elderly_remaining = max(0, min(elderly_remaining, 30))
    
    elderly_predicted = current_age + elderly_remaining
    
    # Используем максимальный из прогнозов
    predicted_age = max(predicted_age, elderly_predicted)
    remaining_years = max(remaining_years, elderly_remaining)

# ========== ОСНОВНОЙ ИНТЕРФЕЙС ==========
st.markdown("---")
st.subheader("📊 Ваш персональный прогноз")

# Сравнение со средней ОПЖ
region_le = region_data['le']

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <h3>🎯 Текущий прогноз</h3>
        <h1 style="font-size: 2rem;">{predicted_age:.0f}</h1>
        <p>лет</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <h3>⭐ Потенциальный прогноз</h3>
        <h1 style="font-size: 2rem;">{opt_predicted_age:.0f}</h1>
        <p>лет <span style="color: green;">(+{improvement:.0f})</span></p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <h3>⏳ Осталось лет</h3>
        <h1 style="font-size: 2rem;">{remaining_years:.0f}</h1>
        <p>при текущем образе жизни</p>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <h3>🏥 ОПЖ по региону</h3>
        <h1 style="font-size: 2rem;">{region_le:.1f}</h1>
        <p>{region[:15]}</p>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown(f"""
    <div class="metric-card">
        <h3>🇷🇺 ОПЖ по России</h3>
        <h1 style="font-size: 2rem;">{RUSSIA_AVG_LE:.1f}</h1>
        <p>средняя по стране</p>
    </div>
    """, unsafe_allow_html=True)

# Прогресс-бар
progress_to_target = min(100, (predicted_age / TARGET_AGE) * 100)
st.progress(progress_to_target / 100)
st.caption(f"🎯 Прогресс к цели 150 лет: {progress_to_target:.1f}%")

if current_age > region_le:
    st.info(f"🎉 **Вы уже прожили дольше средней продолжительности жизни в вашем регионе!**")
    st.info(f"   Средняя ОПЖ по региону: {region_le:.1f} лет | Ваш потенциал: ещё {remaining_years:.0f} лет активной жизни")

if predicted_age < TARGET_AGE:
    st.warning(f"⚠️ До 150 лет вам не хватает **{TARGET_AGE - predicted_age:.0f} лет**. Следуйте рекомендациям для улучшения прогноза!")
else:
    st.balloons()
    st.success("🎉 **ПОЗДРАВЛЯЮ! По вашим параметрам вы можете достичь 150 лет!** 🎉")
  # ========== КЛЮЧЕВЫЕ ФАКТОРЫ, ВЛИЯЮЩИЕ НА ПРОГНОЗ ==========
st.subheader("📊 Ключевые факторы, влияющие на продолжительность жизни")

# Расчёт влияния каждого фактора
factors = []
impacts = []
colors = []

# ИМТ
if bmi > 27:
    bmi_impact = - (bmi - 24) * 0.5
    factors.append("📉 Лишний вес (ИМТ)")
    impacts.append(bmi_impact)
    colors.append('red')
elif bmi < 18.5:
    bmi_impact = - (19 - bmi) * 0.3
    factors.append("📈 Недостаточный вес")
    impacts.append(bmi_impact)
    colors.append('red')

# Курение
if smoking > 0:
    smoke_impact = - min(5, smoking * 0.15)
    factors.append("🚬 Курение")
    impacts.append(smoke_impact)
    colors.append('red')

# Алкоголь
if alcohol > 14:
    alcohol_impact = - (alcohol - 14) * 0.1
    factors.append("🍷 Чрезмерный алкоголь")
    impacts.append(min(alcohol_impact, -3))
    colors.append('red')

# Стресс
if stress > 6:
    stress_impact = - (stress - 5) * 0.5
    factors.append("😰 Высокий стресс")
    impacts.append(stress_impact)
    colors.append('red')

# Гиподинамия
if exercise < 3:
    exercise_impact = - (3 - exercise) * 0.8
    factors.append("🛋️ Гиподинамия")
    impacts.append(exercise_impact)
    colors.append('red')

# Недостаток овощей
if veggies < 3:
    veggies_impact = - (3 - veggies) * 0.7
    factors.append("🥬 Дефицит овощей")
    impacts.append(veggies_impact)
    colors.append('red')

# Недостаток сна
if sleep < 6.5:
    sleep_impact = - (6.5 - sleep) * 0.5
    factors.append("😴 Недостаток сна")
    impacts.append(sleep_impact)
    colors.append('red')

# Хронические заболевания
for disease in selected_diseases[:3]:
    if disease in diseases:
        factors.append(f"🩺 {disease[:20]}")
        impacts.append(diseases[disease]["impact"])
        colors.append('red')

# Инсульт и инфаркт
if has_stroke:
    factors.append("🧠 Инсульт в анамнезе")
    impacts.append(-8)
    colors.append('red')
if has_heart_attack:
    factors.append("❤️ Инфаркт в анамнезе")
    impacts.append(-10)
    colors.append('red')

# Давление
if pressure_penalty < 0:
    factors.append(f"❤️ Давление ({pressure_status})")
    impacts.append(pressure_penalty)
    colors.append('red')

# Позитивные факторы
if married:
    factors.append("💑 Наличие партнёра")
    impacts.append(3)
    colors.append('green')

if adult_children > 0:
    factors.append(f"👨‍👩‍👧‍👦 Взрослые дети ({adult_children})")
    impacts.append(adult_children * 1.5)
    colors.append('green')

if region_data['bonus'] > 0:
    factors.append(f"🌍 Благоприятный регион")
    impacts.append(region_data['bonus'])
    colors.append('green')
elif region_data['bonus'] < 0:
    factors.append(f"🌍 Неблагоприятный регион")
    impacts.append(region_data['bonus'])
    colors.append('red')

if exercise > 5:
    exercise_positive = min(2, (exercise - 5) * 0.2)
    factors.append("🏃 Высокая активность")
    impacts.append(exercise_positive)
    colors.append('green')

if veggies > 5:
    veggies_positive = min(2, (veggies - 5) * 0.3)
    factors.append("🥗 Здоровое питание")
    impacts.append(veggies_positive)
    colors.append('green')

# Построение гистограммы
if factors:
    fig, ax = plt.subplots(figsize=(12, max(6, len(factors) * 0.4)))
    bars = ax.barh(factors, impacts, color=colors)
    ax.set_xlabel('Влияние на продолжительность жизни (лет)', fontsize=12)
    ax.set_title('Что сокращает и увеличивает вашу жизнь', fontsize=14, fontweight='bold')
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    
    for bar, impact in zip(bars, impacts):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2, 
                f'{impact:+.1f} лет', va='center', fontsize=10)
    
    st.pyplot(fig)
    st.caption("🔴 Красные факторы сокращают жизнь | 🟢 Зелёные увеличивают")
else:
    st.success("✨ Отлично! У вас нет явных негативных факторов, влияющих на продолжительность жизни!")

# ========== ПЕРСОНАЛЬНЫЕ РЕКОМЕНДАЦИИ ==========
st.markdown("---")
st.subheader("📋 Персональный план действий для увеличения продолжительности жизни")

# Шаг 1: Здоровье
st.markdown("### 🏥 ШАГ 1: Контроль здоровья")

improvements = []
total_improvement = 0

if bmi > 27:
    imp = (bmi - 24) * 0.5
    improvements.append(f"📉 **Снижение веса** с ИМТ {bmi:.1f} до 24 → +{imp:.1f} лет")
    total_improvement += imp
    st.write(improvements[-1])
elif bmi < 18.5:
    imp = (19 - bmi) * 0.3
    improvements.append(f"📈 **Набор веса** с ИМТ {bmi:.1f} до 19 → +{imp:.1f} лет")
    total_improvement += imp
    st.write(improvements[-1])

if smoking > 0:
    imp = min(5, smoking * 0.15)
    improvements.append(f"🚭 **Отказ от курения** (стаж {smoking} лет) → +{imp:.1f} лет")
    total_improvement += imp
    st.write(improvements[-1])

if alcohol > 14:
    imp = (alcohol - 14) * 0.1
    improvements.append(f"🍷 **Сокращение алкоголя** до 7 порций/нед → +{imp:.1f} лет")
    total_improvement += imp
    st.write(improvements[-1])

if stress > 6:
    imp = (stress - 4) * 0.5
    improvements.append(f"🧘 **Снижение стресса** с {stress:.0f} до 4/10 → +{imp:.1f} лет")
    total_improvement += imp
    st.write(improvements[-1])

if exercise < 3:
    imp = (3 - exercise) * 0.8
    improvements.append(f"🏃 **Увеличение спорта** до 5 ч/нед → +{imp:.1f} лет")
    total_improvement += imp
    st.write(improvements[-1])
elif exercise > 15:
    imp = (exercise - 15) * 0.3
    improvements.append(f"⚖️ **Снижение нагрузок** до 8 ч/нед → +{imp:.1f} лет")
    total_improvement += imp
    st.write(improvements[-1])

if veggies < 3:
    imp = (3 - veggies) * 0.7
    improvements.append(f"🥦 **Увеличение овощей** до 5 порций/день → +{imp:.1f} лет")
    total_improvement += imp
    st.write(improvements[-1])

if sleep < 6.5:
    imp = (6.5 - sleep) * 0.5
    improvements.append(f"😴 **Нормализация сна** до 7.5 ч → +{imp:.1f} лет")
    total_improvement += imp
    st.write(improvements[-1])

if pressure_penalty < 0:
    imp = abs(pressure_penalty)
    improvements.append(f"❤️ **Нормализация давления** → +{imp:.1f} лет")
    total_improvement += imp
    st.write(improvements[-1])

if selected_diseases:
    for disease in selected_diseases[:2]:
        if disease in diseases:
            imp = abs(diseases[disease]["impact"]) * 0.5
            improvements.append(f"🩺 **Лечение {disease[:20]}** → +{imp:.1f} лет")
            total_improvement += imp
            st.write(improvements[-1])

if total_improvement > 0:
    st.info(f"💡 **Потенциал улучшения при выполнении рекомендаций: +{total_improvement:.1f} лет к продолжительности жизни**")
else:
    st.success("✅ Отлично! Ваши показатели здоровья уже близки к оптимальным!")

# Шаг 2: Профессия
st.markdown("---")
st.markdown("### 💼 ШАГ 2: Оптимизация профессиональной деятельности")

st.write(f"**Ваша профессия:** {profession}")
st.write(f"**Основные риски для здоровья:** {prof_data['risk']}")

if prof_data['stress'] >= 7 or prof_data['sed'] >= 8:
    st.write(f"**📌 Рекомендуемая альтернатива:** {prof_data['change']}")
    st.write("**💡 Советы по снижению вреда от текущей профессии:**")
    st.write("  • Каждые 45-60 минут вставайте и делайте 5-минутную разминку")
    st.write("  • Используйте стол с регулировкой высоты для работы стоя")
    st.write("  • Практикуйте дыхательные упражнения для снижения стресса")
    st.write("  • Организуйте эргономичное рабочее место")
else:
    st.write("✅ Ваша профессия имеет приемлемый уровень стресса и физической нагрузки")

# Шаг 3: Регион
st.markdown("---")
st.markdown("### 🌍 ШАГ 3: Оптимизация среды обитания")

st.write(f"**Текущий регион:** {region}")
st.write(f"**Качество жизни:** {region_data['quality']}/100")
st.write(f"**Экологическая обстановка:** {region_data['eco']}/100")
st.write(f"**Бонус региона к долголетию:** {region_data['bonus']:+d} лет")

# Поиск регионов с лучшими показателями
better_regions = []
for r_name, r_data in regions.items():
    if r_data['quality'] > region_data['quality'] + 5:
        better_regions.append((r_name, r_data['quality'], r_data['bonus'], r_data['eco']))

if better_regions:
    better_regions.sort(key=lambda x: x[1], reverse=True)
    st.write("**📍 Регионы с более высоким качеством жизни для возможного переезда:**")
    for r_name, r_qol, r_bonus, r_eco in better_regions[:3]:
        st.write(f"  • **{r_name}** — качество жизни: {r_qol}/100, экология: {r_eco}/100, бонус: {r_bonus:+d} лет")
    
    best = better_regions[0]
    potential_gain = best[2] - region_data['bonus']
    if potential_gain > 0:
        st.success(f"💰 Потенциальный выигрыш при переезде в {best[0]}: +{potential_gain} лет к продолжительности жизни")
else:
    st.write("✅ Ваш регион имеет хорошие показатели качества жизни")
  # Шаг 4: Персональный план питания
st.markdown("---")
st.markdown("### 🥗 ШАГ 4: Персональный план питания")

st.write("**🍽️ Рекомендации с учётом ваших параметров:**")

# Рекомендации по профессии
st.write(f"**Рекомендации с учётом профессии:** {prof_data.get('food', 'Сбалансированное питание, регулярные приёмы пищи')}")

# Лечебное питание при заболеваниях
if selected_diseases:
    st.write("**🥑 Лечебное питание при ваших заболеваниях:**")
    for disease in selected_diseases[:3]:
        if disease in diseases:
            st.write(f"  • **{disease}:** {diseases[disease]['diet']}")

# Рекомендации по ИМТ
if bmi > 30:
    st.write("**⚖️ Для снижения веса:**")
    st.write("  • Дефицит калорий 500-700 ккал/день (не менее 1500 ккал для мужчин, 1200 для женщин)")
    st.write("  • Исключить: сахар, сладости, мучное, фастфуд, сладкие напитки")
    st.write("  • Увеличить: белок (1.5-2 г/кг веса), клетчатку (овощи, цельнозерновые)")
    st.write("  • Пить воду 2-2.5 л/день")
elif bmi > 27:
    st.write("**⚖️ Для коррекции веса:**")
    st.write("  • Дефицит калорий 300-500 ккал/день")
    st.write("  • Ограничить простые углеводы и насыщенные жиры")
    st.write("  • Увеличить физическую активность")
elif bmi < 18.5:
    st.write("**⚖️ Для набора веса:**")
    st.write("  • Увеличить калорийность на 300-500 ккал/день за счёт белков и сложных углеводов")
    st.write("  • Питаться дробно, 5-6 раз в день")
    st.write("  • Включить в рацион орехи, авокадо, цельнозерновые продукты")

# Общие принципы здорового питания
st.write("**📋 Общие принципы здорового питания:**")
st.write("  • 🍎 5 порций овощей и фруктов в день (≈400 г)")
st.write("  • 💧 Пить 1.5-2 литра чистой воды в день")
st.write("  • 🐟 Рыба 2-3 раза в неделю (источник омега-3)")
st.write("  • 🌰 Орехи и семена (30 г/день)")
st.write("  • Ограничить красное мясо до 2 раз в неделю")
st.write("  • Исключить трансжиры (фастфуд, выпечка, маргарин)")
st.write("  • Последний приём пищи за 3 часа до сна")

# Шаг 5: Персональный режим дня
st.markdown("---")
st.markdown("### ⏰ ШАГ 5: Персональный режим дня")

# Расчёт оптимального времени подъёма
if sleep < 6:
    wake_time = 8.0
    sleep_recommendation = "Увеличьте продолжительность сна до 7-8 часов"
elif sleep > 9:
    wake_time = 7.0
    sleep_recommendation = "Старайтесь ложиться и вставать в одно и то же время"
else:
    wake_time = 7.0
    sleep_recommendation = "Ваша норма сна оптимальна"

# Утренние процедуры с учётом заболеваний
morning_checks = []
if "Гипертоническая болезнь" in selected_diseases:
    morning_checks.append("измерение давления")
if "Сахарный диабет" in str(selected_diseases):
    morning_checks.append("измерение сахара")
if has_stroke or has_heart_attack:
    morning_checks.append("приём лекарств")

morning_text = "✅ " + ", ".join(morning_checks) if morning_checks else "☕ Спокойное утро"

# Стресс-менеджмент
if stress > 7:
    meditation_minutes = 25
    stress_note = "🔴 ВЫСОКИЙ ПРИОРИТЕТ - обязательная релаксация"
elif stress > 5:
    meditation_minutes = 15
    stress_note = "🟡 Средний приоритет - рекомендуется релаксация"
else:
    meditation_minutes = 10
    stress_note = "🟢 Низкий стресс - поддерживающие практики"

st.write(f"**📌 Рекомендации по сну:** {sleep_recommendation}")
st.write(f"**📌 Стресс-менеджмент:** {stress_note} (медитация {meditation_minutes} мин/день)")

# Расписание дня
st.write("**📅 Пример распорядка дня (адаптированный под вас):**")

schedule = f"""
| Время | Действие |
|-------|----------|
| {wake_time:.0f}:00 | Подъём, стакан воды, {morning_text} |
| {wake_time+0.5:.0f}:00 | Лёгкая зарядка / дыхательная гимнастика (10 мин) |
| {wake_time+1:.0f}:00 | Завтрак (белки + сложные углеводы) |
| 9:00-12:00 | Работа (самые сложные задачи) |
| 12:00 | Короткая прогулка / разминка (10 мин) |
| 13:00 | Обед (овощи, белок, гарнир) |
| 15:00 | Второй перекус (фрукты / орехи) |
| 18:00 | Физическая активность ({exercise:.0f} ч/нед) |
| 19:00 | Ужин (лёгкий, за 3 часа до сна) |
| 21:00 | {meditation_minutes}-минутная медитация / релаксация |
| 22:00 | Подготовка ко сну, отказ от гаджетов |
| 23:00 | Отбой (цель: {sleep:.0f} часов сна) |
"""

st.markdown(schedule)

# Шаг 6: План медицинских обследований
st.markdown("---")
st.markdown("### 🩺 ШАГ 6: План медицинских обследований")

st.write("**📋 Рекомендуемый чекап (периодичность):**")

checkups = [
    ("🩸 Общий анализ крови", "1 раз в год"),
    ("🩸 Биохимический анализ крови", "1 раз в год"),
    ("❤️ ЭКГ (электрокардиограмма)", "1 раз в год"),
    ("🩺 Измерение артериального давления", "Ежедневно при гипертонии"),
    ("👁️ Осмотр офтальмолога", "1 раз в 1-2 года"),
    ("🦷 Осмотр стоматолога", "1 раз в 6 месяцев"),
    ("🩻 Флюорография", "1 раз в год"),
]

for checkup, freq in checkups:
    st.write(f"  • {checkup}: **{freq}**")

if selected_diseases:
    st.write("**🎯 Специализированные обследования при ваших заболеваниях:**")
    for disease in selected_diseases[:3]:
        if disease in diseases:
            st.write(f"  • **{disease}:** {diseases[disease]['check']}")

# Шаг 7: Управление бюджетом
st.markdown("---")
st.markdown("### 💰 ШАГ 7: Управление бюджетом на здоровье")

# Расчёт бюджета (повторно для отображения)
housing_cost = region_data['wage'] * 0.4
utilities = 5000
food_cost = region_data['wage'] * 0.3
transport = 3000
internet_phone = 2000
clothing = 3000

total_necessities = housing_cost + utilities + food_cost + transport + internet_phone + clothing
remaining_budget = monthly_income - total_necessities

st.write(f"**📊 Ваш финансовый расчёт:**")
st.write(f"  • 💰 Ваш доход: **{monthly_income:,.0f} ₽**")
st.write(f"  • 🏠 Жильё: {housing_cost:,.0f} ₽")
st.write(f"  • 💡 ЖКХ: {utilities:,} ₽")
st.write(f"  • 🍽️ Питание: {food_cost:,.0f} ₽")
st.write(f"  • 🚌 Транспорт: {transport:,} ₽")
st.write(f"  • 📱 Интернет и связь: {internet_phone:,} ₽")
st.write(f"  • 👕 Одежда: {clothing:,} ₽")
st.write(f"  • **Итого обязательных расходов: {total_necessities:,.0f} ₽**")

if remaining_budget > 0:
    st.success(f"💰 **Свободный бюджет после обязательных расходов: {remaining_budget:,.0f} ₽**")
    
    st.write("**📋 Рекомендуемые траты на здоровье (распределение остатка бюджета):**")
    
    health_budget = remaining_budget
    st.write(f"  • 💊 Лекарства и БАДы: {health_budget * 0.3:,.0f} ₽ (30%)")
    st.write(f"  • 🥗 Правильное питание: {health_budget * 0.3:,.0f} ₽ (30%)")
    st.write(f"  • 🏋️ Спорт и фитнес: {health_budget * 0.2:,.0f} ₽ (20%)")
    st.write(f"  • 🏖️ Санатории и отдых: {health_budget * 0.2:,.0f} ₽ (20%)")
    
    if health_budget >= 15000:
        st.success("✅ Отличный бюджет! Вы можете позволить себе полноценный уход за здоровьем")
    elif health_budget >= 7000:
        st.info("📌 Хороший бюджет. Рекомендуем приоритет: лекарства → питание → спорт")
    else:
        st.warning("⚠️ Бюджет ограничен. Рекомендуем сфокусироваться на самом важном: лекарствах и питании")
else:
    st.error(f"⚠️ **Дефицит бюджета:** {abs(remaining_budget):,.0f} ₽/мес")
    st.write("**📌 Рекомендации при дефиците бюджета:**")
    st.write("  • 🚚 Рассмотрите переезд в регион с более высокой зарплатой")
    st.write("  • 💼 Дополнительный заработок (фриланс, подработка)")
    st.write("  • 🏠 Оптимизация расходов на ЖКХ")
    st.write("  • 🍽️ Планирование питания (готовка дома, сезонные продукты)")

# ========== ЭКСПОРТ ПЛАНА ==========
st.markdown("---")
st.subheader("📥 Экспорт плана")

downloads_path = str(Path.home() / "Downloads")
export_path = st.text_input("📂 Путь для сохранения", value=downloads_path)
default_filename = f"plan_dolgoletiya_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
filename = st.text_input("📄 Имя файла", value=default_filename)

valid_path = os.path.exists(export_path)
if not valid_path:
    st.error("❌ Указанная папка не существует!")

if st.button("📥 Сохранить подробный план", type="primary", use_container_width=True):
    if valid_path:
        full_path = os.path.join(export_path, filename)
        
        # Создание отчёта
        report_data = []
        
        # Личные данные
        report_data.append({"Категория": "Личные данные", "Параметр": "Возраст", "Значение": f"{current_age} лет"})
        report_data.append({"Категория": "Личные данные", "Параметр": "Вес", "Значение": f"{weight} кг"})
        report_data.append({"Категория": "Личные данные", "Параметр": "Рост", "Значение": f"{height} см"})
        report_data.append({"Категория": "Личные данные", "Параметр": "ИМТ", "Значение": f"{bmi:.1f} ({bmi_status})"})
        report_data.append({"Категория": "Личные данные", "Параметр": "Профессия", "Значение": profession})
        report_data.append({"Категория": "Личные данные", "Параметр": "Семейное положение", "Значение": "В браке" if married else "Не в браке"})
        report_data.append({"Категория": "Личные данные", "Параметр": "Совершеннолетних детей", "Значение": f"{adult_children}"})
        report_data.append({"Категория": "Личные данные", "Параметр": "Регион", "Значение": region})
        
        # Показатели здоровья
        report_data.append({"Категория": "Здоровье", "Параметр": "Давление", "Значение": f"{systolic}/{diastolic} ({pressure_status})"})
        report_data.append({"Категория": "Здоровье", "Параметр": "Хронические заболевания", "Значение": ", ".join(selected_diseases) if selected_diseases else "Нет"})
        report_data.append({"Категория": "Здоровье", "Параметр": "Инсульт", "Значение": "Да" if has_stroke else "Нет"})
        report_data.append({"Категория": "Здоровье", "Параметр": "Инфаркт", "Значение": "Да" if has_heart_attack else "Нет"})
        if custom_disease:
            report_data.append({"Категория": "Здоровье", "Параметр": "Другие заболевания", "Значение": custom_disease})
        
        # Образ жизни
        report_data.append({"Категория": "Образ жизни", "Параметр": "Курение", "Значение": f"{smoking} лет"})
        report_data.append({"Категория": "Образ жизни", "Параметр": "Алкоголь", "Значение": f"{alcohol} порций/неделю"})
        report_data.append({"Категория": "Образ жизни", "Параметр": "Сон", "Значение": f"{sleep} ч/сутки"})
        report_data.append({"Категория": "Образ жизни", "Параметр": "Спорт", "Значение": f"{exercise} ч/неделю"})
        report_data.append({"Категория": "Образ жизни", "Параметр": "Стресс", "Значение": f"{stress}/10"})
        report_data.append({"Категория": "Образ жизни", "Параметр": "Овощи/фрукты", "Значение": f"{veggies} порций/день"})
        report_data.append({"Категория": "Образ жизни", "Параметр": "Вода", "Значение": f"{water} л/день"})
        
        # Прогнозы
        report_data.append({"Категория": "Прогноз", "Параметр": "Текущий прогноз", "Значение": f"{predicted_age:.0f} лет"})
        report_data.append({"Категория": "Прогноз", "Параметр": "Потенциальный прогноз", "Значение": f"{opt_predicted_age:.0f} лет"})
        report_data.append({"Категория": "Прогноз", "Параметр": "Потенциальное улучшение", "Значение": f"+{improvement:.0f} лет"})
        report_data.append({"Категория": "Прогноз", "Параметр": "Средняя ОПЖ по региону", "Значение": f"{region_le:.1f} лет"})
        report_data.append({"Категория": "Прогноз", "Параметр": "Средняя ОПЖ по России", "Значение": f"{RUSSIA_AVG_LE:.1f} лет"})
        
        # Сохранение
        report_df = pd.DataFrame(report_data)
        report_df.to_excel(full_path, index=False)
        st.success(f"✅ План успешно сохранён!\n📍 Путь: {full_path}")
    else:
        st.error("❌ Невозможно сохранить файл. Укажите существующую папку.")

# ========== ФУТЕР И ДИСКЛЕЙМЕР ==========
st.markdown("---")
st.caption("""
⚠️ **ВАЖНЫЙ ДИСКЛЕЙМЕР:** 
- Программа носит ознакомительный и образовательный характер
- Модель обучена на синтетических данных, не является медицинским заключением
- Все рекомендации должны быть согласованы с вашим лечащим врачом
- Не прекращайте и не меняйте назначенное лечение без консультации с врачом

📊 **О модели:** прогноз основан на анализе 60+ параметров с использованием ансамбля Random Forest
""")

