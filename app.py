import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

# Configuración de la página
st.set_page_config(page_title="Predicción de Crédito", layout="wide")

# --- CARGAR RECURSOS ---
@st.cache_resource
def load_resources():
    # Carga el archivo .keras que subiste
    model = tf.keras.models.load_model('modelo_credito.keras')
    # Carga el escalador y la lista de columnas (debes haberlos guardado en el entrenamiento)
    scaler = joblib.load('scaler.pkl') 
    features = joblib.load('features.pkl') 
    return model, scaler, features

try:
    model, scaler, features = load_resources()
except Exception as e:
    st.error("⚠️ No se encontraron los archivos necesarios (modelo_credito.keras, scaler.pkl, columnas.pkl).")
    st.stop()

st.title("💳 Clasificador de Riesgo Crediticio (ANN)")
st.markdown("Esta aplicación utiliza una Red Neuronal Densa para clasificar el perfil crediticio de un cliente.")

# --- INTERFAZ DE USUARIO ---
with st.sidebar:
    st.header("Parámetros del Cliente")
    age = st.slider("Edad", 18, 100, 30)
    income = st.number_input("Ingreso Anual", value=50000)
    bank_acc = st.number_input("Número de cuentas bancarias", 0, 30, 2)
    cards = st.number_input("Número de tarjetas de crédito", 0, 30, 3)
    interest = st.slider("Tasa de Interés (%)", 0.0, 40.0, 12.0)
    debt = st.number_input("Deuda Pendiente ($)", value=1500.0)
    
    # Categorías principales
    credit_mix = st.selectbox("Mix de Crédito", ["Good", "Standard", "Bad"])
    payment_min = st.selectbox("¿Paga el mínimo?", ["Yes", "No"])

st.info("Complete los datos en el panel izquierdo para ver la predicción.")

# --- PROCESAMIENTO DE DATOS ---
# Crear un diccionario con los datos básicos
datos_usuario = {
    'Age': age,
    'Annual_Income': income,
    'Num_Bank_Accounts': bank_acc,
    'Num_Credit_Card': cards,
    'Interest_Rate': interest,
    'Outstanding_Debt': debt,
    'Credit_Mix': credit_mix,
    'Payment_of_Min_Amount': payment_min
}

# Convertir a DataFrame
input_df = pd.DataFrame([datos_usuario])

# 1. Aplicar One-Hot Encoding (Dummies)
input_encoded = pd.get_dummies(input_df)

# 2. RE-INDEXAR (Crucial): Esto ajusta las columnas a las 6299 que espera el modelo
# Rellena con 0 las columnas que no están presentes en la entrada actual
input_final = input_encoded.reindex(columns=features, fill_value=0)

# 3. Escalar los datos
input_scaled = scaler.transform(input_final)

# --- PREDICCIÓN ---
if st.button("Realizar Diagnóstico Crediticio"):
    with st.spinner('Procesando datos...'):
        prediction = model.predict(input_scaled)
        clase_predicha = np.argmax(prediction)
        probabilidad = np.max(prediction) * 100

    # Mapeo de resultados
    categorias = {0: "Pobre (Riesgo Alto)", 1: "Estándar", 2: "Bueno (Riesgo Bajo)"}
    colores = {0: "red", 1: "orange", 2: "green"}

    st.markdown(f"### Resultado: :{colores[clase_predicha]}[{categorias[clase_predicha]}]")
    
    # Mostrar métricas de confianza
    col1, col2 = st.columns(2)
    col1.metric("Confianza", f"{probabilidad:.2f}%")
    col2.progress(probabilidad / 100)

    if clase_predicha == 0:
        st.error("El cliente tiene una alta probabilidad de incumplimiento.")
    elif clase_predicha == 1:
        st.warning("El cliente tiene un perfil de riesgo moderado.")
    else:
        st.success("El cliente es apto para productos financieros premium.")