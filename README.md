# 🏈 PREDICTOR DE CORNERS EN FÚTBOL CON XGBOOST

Sistema completo de Machine Learning para predecir el número total de **corners en partidos de fútbol** usando datos reales de 6 ligas europeas y XGBoost.

**Precisión:** ~55-70% en datos reales | Analiza 26 variables por partido

---

## 📊 ¿QUÉ HACE ESTE SISTEMA?

Predice cuántos **corners totales** habrá en un partido analizando:
- 📈 Estadísticas de los equipos (últimos 5 partidos)
- 🎯 Índices calculados: presión, dominio, pánico defensivo
- ⭐ Ratings ELO y contexto del partido
- 🏆 Ligas europeas: Premier, La Liga, Bundesliga, Ligue 1, Serie A, Eredivisie

**Output:** Predicción de corners + Probabilidades Over/Under + Confianza

---

## 🚀 ORDEN DE EJECUCIÓN (3 pasos)

### PASO 1️⃣: Descargar datos reales (5 minutos)
```bash
python3 data_collector.py
```
**Qué hace:** Descarga 1265 partidos reales desde football-data.org API
- Selecciona opción **7** para 2025-26 (o **1** para 2024-25)
- Genera: `todas_las_ligas_2025.csv`
- **Necesario:** Primera vez o para actualizar datos

---

### PASO 2️⃣: Entrenar modelo (2-3 minutos)
```bash
python3 train_with_real_data.py
```
**Qué hace:** Entrena XGBoost con los datos descargados
- Lee CSV: `todas_las_ligas_2025.csv`
- Calcula 26 features engineered
- Entrena con 80% datos, valida con 20%
- Muestra precisión (R² típico: 55-62%)
- **Genera:** `corners_model_real_data.pkl` (modelo básico)
- **Necesario:** Después de descargar datos nuevos

---

### PASO 3️⃣: Hacer predicciones (inmediato)
```bash
python3 simple_predictor.py
```
**Qué hace:** Interfaz interactiva para predecir corners
1. Elige modelo: Básico (55%) o Avanzado (54%)
2. Selecciona Liga (1-6)
3. Elige Equipo Local (1-20)
4. Elige Equipo Visitante (1-20)
5. 📊 Obtén predicción con probabilidades Over/Under

**Output típico:**
```
Partido: Manchester City vs Arsenal
Corners predichos: 8.34

📊 Porcentaje de confianza: 8.7% 🔴 BAJA

Probabilidades:
  ✓ Over 8.5:   45.65% | Under 8.5:  54.35%
  ✓ Over 9.5:   21.89% | Under 9.5:  78.11%
  ✓ Over 10.5:   7.46% | Under 10.5:  92.54%

Variables consideradas: 26 (todas con valores calculados)
```

---

## 📁 ARCHIVOS Y SUS FUNCIONES

### 🔧 Scripts de ejecución:

| Archivo | Descripción | Ejecutar cuando |
|---------|-----------|-----------|
| **data_collector.py** | 📥 Descarga partidos reales desde API football-data.org | Necesitas datos nuevos |
| **train_with_real_data.py** | 📚 Entrena modelo básico con datos del CSV | Después de descargar datos |
| **train_advanced.py** | ⚡ Entrena modelo alternativo con hiperparámetros mejorados | Quieres optimizar |
| **simple_predictor.py** | 🎯 Interfaz de usuario para hacer predicciones | Quieres predecir |

### 🧠 Script central (NO EDITAR):

| Archivo | Descripción |
|---------|-----------|
| **master.py** | Core del ML: XGBoost, feature engineering, escalado StandardScaler |

### 📦 Archivos generados automáticamente:

| Archivo | Creado por | Descripción |
|---------|-----------|-----------|
| **corners_model_real_data.pkl** | train_with_real_data.py | ✅ Modelo básico (55% precisión) - NECESARIO |
| **corners_model_advanced_real.pkl** | train_advanced.py (opción 2) | Modelo alternativo (54% precisión) - OPCIONAL |
| **todas_las_ligas_2025.csv** | data_collector.py | 1265 partidos descargados - REGENERABLE |

---

## 🔄 FLUJO COMPLETO

```
1. data_collector.py
   ↓ Descarga partidos: todas_las_ligas_2025.csv

2. train_with_real_data.py
   ↓ Lee CSV → Calcula 26 features → Entrena XGBoost
   ↓ Genera: corners_model_real_data.pkl (R² ~55%)

3. simple_predictor.py
   ↓ Carga modelo → Selecciona equipos → Predice
   ↓ Output: Corners predichos + Probabilidades
```

---

## 🧠 26 CARACTERÍSTICAS DEL MODELO

El modelo calcula automáticamente estas features:

### Estadísticas básicas:
- Centros, despejes, intercepciones, tiros bloqueados, faltas (local/visitante)
- Precisión de pases, posesión en tercio final (local/visitante)
- Forma reciente de 5 partidos (local/visitante)

### Índices calculados:
- **Índice de presión** = (Centros × Despejes rival) / 100
- **Ratio de sitio** = (Posesión × Tiros bloqueados) / 100
- **Pánico defensivo** = Despejes / (Intercepciones + 1)

### Contexto:
- Diferencia ELO (fuerza del equipo)
- Si es partido importante

### Probabilidades (output):
- Over/Under 8.5, 9.5, 10.5 corners
- Confianza de análisis (0-100%)

**Ver detalles completos:** VARIABLES_DEL_MODELO.md

---

## 💡 EJEMPLOS DE USO

### Usar modelo básico (más estable):
```bash
python3 simple_predictor.py
# Selecciona: 1 (modelo básico)
```

### Usar modelo avanzado (parámetros optimizados):
```bash
python3 simple_predictor.py
# Selecciona: 2 (modelo avanzado)
# (Solo aparece si existe corners_model_advanced_real.pkl)
```

### Regenerar modelo con datos nuevos:
```bash
python3 data_collector.py        # Descarga nuevos datos
python3 train_with_real_data.py  # Entrena nuevo modelo
python3 simple_predictor.py      # Usa el nuevo modelo
```

### Entrenar modelo alternativo:
```bash
python3 train_advanced.py
# Selecciona opción 2 para generar corners_model_advanced_real.pkl
```

### Analizar modelo:
```bash
python3 train_advanced.py
# Opciones: Validación cruzada, Importancia de features, Estadísticas
```

---

## ⚙️ REQUISITOS

```bash
pip install -r requirements.txt
```

Incluye: pandas, numpy, scikit-learn, xgboost, requests, scipy

---

## 📈 PRECISIÓN Y CONFIABILIDAD

- **R² típico:** 55-70% (datos reales)
- **MAE típico:** 0.96-1.0 corners
- **Validación:** Train/test 80/20, cross-validation disponible en train_advanced.py

El modelo es una **herramienta estadística** basada en datos históricos, NO un profeta.

---

## 🔧 TROUBLESHOOTING

| Problema | Solución |
|----------|----------|
| "Modelo no encontrado" | Ejecuta `python3 train_with_real_data.py` |
| "CSV no encontrado" | Ejecuta `python3 data_collector.py` |
| "Predicción parece rara" | Es normal en partidos atípicos. Revisa % confianza |
| "Solo muestra 1 opción de modelo" | El modelo avanzado no existe. Ejecuta `python3 train_advanced.py` opción 2 |

---

## 📚 DOCUMENTACIÓN ADICIONAL

1. **README.md** - Guía general y orden de ejecución (este archivo)
2. **VARIABLES_DEL_MODELO.md** - Explicación detallada de cada una de las 26 variables
3. **requirements.txt** - Todas las dependencias Python necesarias

---

## 🔐 SOBRE LOS ARCHIVOS .pkl

### ¿Qué son?
Archivos Python serializados que contienen el modelo XGBoost entrenado (pesos, parámetros, escaladores).

### ¿Necesito más de uno?
**Solo necesitas:** `corners_model_real_data.pkl` para hacer predicciones.
**Opcional:** `corners_model_advanced_real.pkl` para alternativa.

### ¿Puedo regenerarlos?
Sí, ejecuta:
```bash
python3 train_with_real_data.py  # Regenera corners_model_real_data.pkl
python3 train_advanced.py # opción 2  # Regenera corners_model_advanced_real.pkl
```

### ¿Puedo compartirlos?
Sí, puedes compartir estos archivos con otros usuarios. Solo necesitan los 3 archivos esenciales:
- `master.py`
- `simple_predictor.py`
- `corners_model_real_data.pkl`

---

**Última actualización:** 13 de marzo de 2026
