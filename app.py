"""Aplicación del modelo (nivel 1 de la sección F6B).

Qué hace: abre modelo.joblib, el paquete que guarda el cuaderno 12, y arma
solo un formulario web con un campo por cada pista. Cuando la persona pulsa
«Calcular», le pasa esos datos al modelo y muestra la respuesta.

Qué se cambia para cada proyecto: solo el bloque TEXTOS (parte 2).
"""

# =====================================================================
# 1. LIBRERÍAS: herramientas que el programa necesita
# =====================================================================
import joblib            # abre el archivo modelo.joblib que se guardó en Colab
import pandas as pd      # arma la tabla con los datos del caso, igual que en Colab
import streamlit as st   # convierte este programa en una página web con formulario


# =====================================================================
# 2. TEXTOS: lo que ve la persona en la página
# =====================================================================
TITULO = "Alerta temprana de retrasos"
DESCRIPCION = "Ingrese los datos del pedido y pulse Calcular."
RESULTADO = "Probabilidad de que el pedido llegue tarde"
SI_SUPERA = "Riesgo alto: avise a su cliente y ajuste la fecha de entrega"
NO_SUPERA = "Riesgo bajo: mantenga la fecha estimada"
ETIQUETAS = {
    "Shipping Mode": "Modo de envío",
    "Market": "Mercado de destino",
    "Order Region": "Región de destino",
    "Category Name": "Categoría del producto",
    "Order Item Quantity": "Cantidad de unidades",
    "Sales": "Monto de la venta (US$)",
    "Type": "Tipo de pago",
    "Customer Segment": "Segmento del cliente",
}
OPCIONES = {}
GRUPOS = {}
AVISO = "Ejemplo académico con datos públicos (DataCo). La decisión final la toma el importador."
# ---------------------------------------------------------------- de aquí para abajo no se cambia

st.set_page_config(page_title=TITULO)


# =====================================================================
# 3. ABRIR EL MODELO: una sola vez
# =====================================================================
@st.cache_resource
def cargar_paquete():
    return joblib.load("modelo.joblib")


# =====================================================================
# 4. LEER EL PAQUETE: qué guardó el cuaderno 12 en modelo.joblib
# =====================================================================
paquete = cargar_paquete()
modelo = paquete["modelo"]                             # el modelo ya entrenado
TIPO = paquete.get("tipo", "clasificacion")            # clasificación, regresión o agrupamiento
COLUMNAS = paquete["columnas"]                         # las columnas que vio el modelo, en su orden
PISTAS = paquete.get("pistas", COLUMNAS)               # las columnas del CSV original
CAMPOS = paquete.get("campos", {})                     # cómo es cada pista: número (con su rango) u opciones

st.title(TITULO)
st.write(DESCRIPCION)


# =====================================================================
# 5. EL FORMULARIO: un campo por cada pista
# =====================================================================
with st.form("caso"):
    valores = {}
    for pista in PISTAS:
        campo = CAMPOS.get(pista, {"tipo": "numero"})
        texto = ETIQUETAS.get(pista, pista.replace("_", " ").capitalize())

        if campo["tipo"] == "opciones":
            valores[pista] = st.selectbox(texto, campo["opciones"],
                                          format_func=lambda v, p=pista: str(OPCIONES.get(p, {}).get(v, v)))
        elif campo.get("entero", True):
            valores[pista] = st.number_input(texto, min_value=int(campo.get("min", 0)),
                                             max_value=int(campo.get("max", 10**9)),
                                             value=int(campo.get("valor", campo.get("min", 0))), step=1)
        else:
            valores[pista] = st.number_input(texto, min_value=float(campo["min"]),
                                             max_value=float(campo["max"]), value=float(campo["valor"]))

    enviar = st.form_submit_button("Calcular")


# =====================================================================
# 6. LA PREDICCIÓN: solo cuando se pulsa «Calcular»
# =====================================================================
if enviar:
    caso = pd.get_dummies(pd.DataFrame([valores]), dtype=int)
    caso = caso.reindex(columns=COLUMNAS, fill_value=0)

    if TIPO == "clasificacion":
        UMBRAL = paquete["umbral"]
        p = float(modelo.predict_proba(caso)[0, 1])
        st.metric(RESULTADO, f"{p:.0%}")
        if p > UMBRAL:
            st.warning(f"{SI_SUPERA} (supera el umbral de {UMBRAL:.0%}).")
        else:
            st.success(f"{NO_SUPERA} (no supera el umbral de {UMBRAL:.0%}).")
    elif TIPO == "regresion":
        valor = float(modelo.predict(caso)[0])
        st.metric(RESULTADO, f"{valor:,.2f}")
    else:
        grupo = int(modelo.predict(caso)[0])
        st.metric(RESULTADO, GRUPOS.get(grupo, f"Grupo {grupo}"))

    st.caption(AVISO)
