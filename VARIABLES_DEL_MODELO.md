# 📊 DOCUMENTACIÓN COMPLETA DE VARIABLES DEL MODELO

## 1. FUENTES DE DATOS

### 1.1 Datos Descargados (API football-data.org)

Cuando ejecutas `python3 data_collector.py`, se descargan datos reales desde **football-data.org**:

```
API: https://api.football-data.org/v4/
Formato: JSON
Datos almacenados: CSV (todas_las_ligas_2025.csv o todas_las_ligas_2024.csv)
```

**¿Qué datos se descargan?**

Para CADA PARTIDO se obtiene:
- Fecha del partido
- Equipo local y visitante
- Goles marcados
- Corners totales ✅ (DATO CLAVE - Lo que predecimos)
- Tiros totales
- Tiros a puerta
- Posesión
- Tarjetas

**Ligas que se descargan (6 ligas europeas):**
- Premier League (PL)
- La Liga (PD) 
- Bundesliga (BL1)
- Serie A (SA)
- Ligue 1 (FL1)
- Eredivisie (ED)

---

## 2. VARIABLES BÁSICAS (Del CSV descargado)

Estas se extraen directamente del CSV:

### 2.1 Variables de RESULTADO

| Variable | Fuente | Tipo | Rango | Ejemplo |
|----------|--------|------|-------|---------|
| `corners_total` | CSV directo | Entero | 0-25 | 9 |
| `goles_local` | CSV directo | Entero | 0-10 | 2 |
| `goles_visitante` | CSV directo | Entero | 0-10 | 1 |
| `tiros_local` | CSV directo | Entero | 5-30 | 15 |
| `tiros_visitante` | CSV directo | Entero | 5-30 | 12 |

**Nota**: `corners_total` es la **META** (lo que predecimos), NO se usa como variable.

### 2.2 Variables de CONTEXTO

| Variable | Fuente | Tipo | Valores |
|----------|--------|------|---------|
| `fecha` | CSV directo | Date | 2025-08-17 |
| `equipo_local` | CSV directo | String | Manchester City |
| `equipo_visitante` | CSV directo | String | Arsenal |
| `liga` | CSV directo | String | PL, PD, BL1, SA, FL1, ED |
| `temporada` | CSV directo | Integer | 2024 o 2025 |

---

## 3. VARIABLES DERIVADAS (Calculadas desde datos básicos)

Estas se **CREAN** a partir de los datos del CSV:

### 3.1 Estadísticas de ATAQUE

**¿Cómo se obtienen?** Promediando los últimos 5 partidos de cada equipo.

```python
# En train_with_real_data.py:
for each match:
    home_team = match['equipo_local']
    # Buscar últimos 5 partidos del home_team
    last_5_matches = df[df['equipo_local'] == home_team].tail(5)
    
    # Promediar cada variable
    corners_for_home = last_5_matches['corners_total'].mean()
    shots_home = last_5_matches['tiros_local'].mean()
    # ... etc
```

| Variable | Cálculo | Valor Típico | Significado |
|----------|---------|--------------|-------------|
| `corners_for_home` | Promedio corners en últimos 5 partidos | 6.5 | Corners que obtiene en casa |
| `corners_for_away` | Promedio corners en últimos 5 partidos fuera | 5.2 | Corners que obtiene visitando |
| `shots_home` | Promedio tiros en últimos 5 partidos | 14.3 | Tiros que dispara en casa |
| `shots_on_target_home` | Promedio tiros a puerta | 5.8 | Tiros bien dirigidos |
| `shots_blocked_home` | Promedio tiros bloqueados | 4.5 | Defensa activa |
| `crosses_home` | Promedio centros desde bandas | 12.1 | Ataques por banda |
| `clearances_home` | Promedio despejes | 18.7 | Defensa lanzando balón |
| `interceptions_home` | Promedio interceptaciones | 9.3 | Defensa anticipando |
| `fouls_home` | Promedio faltas | 13.2 | Contacto físico |

**Ídem para `_away` (visitante) y `_against` (en contra)**

---

## 4. VARIABLES CALCULADAS (Transformaciones avanzadas)

Estas se **CREAN** combinando múltiples variables básicas:

### 4.1 Índices de Presión

```python
# En master.py - CornerFeatureEngineer.calculate_pressure_index()

pressure_index_home = (crosses_home * clearances_away) / 100

Interpretación:
- Más centros del equipo local × más despejes del rival = presión
- Valores bajos (0-1): Baja presión
- Valores medios (1-3): Presión normal
- Valores altos (3+): Alta presión = muchos corners
```

**Ejemplo real:**
```
Manchester City: 15 centros × Rival 16 despejes = 2.4 índice presión
```

### 4.2 Ratio de Sitio

```python
# En master.py - CornerFeatureEngineer.calculate_siege_ratio()

siege_ratio_home = (possession_final_third_home * shots_blocked_home) / 100

Interpretación:
- Más posesión en zona de ataque × tiros bloqueados = dominio
- Valores bajos (0-2): Poco control
- Valores medios (2-4): Control normal
- Valores altos (4+): Dominio total = muchos corners
```

**Ejemplo:**
```
Barcelona: 52% posesión tercio final × 6 tiros bloqueados = 3.12 ratio
```

### 4.3 Pánico Defensivo

```python
# En master.py - CornerFeatureEngineer.calculate_defensive_panic()

defensive_panic_home = clearances_home / (interceptions_home + 1)

Interpretación:
- Despejes / (Intercepciones + 1)
- Valores bajos (0-1): Defensa tranquila y ordenada
- Valores medios (1-2): Defensa normal
- Valores altos (2+): Defensa en pánico = muchos corners
```

**Ejemplo:**
```
Equipo defensivo: 20 despejes / (12 intercepciones + 1) = 1.54 pánico
```

### 4.4 Diferencia ELO

```python
# En master.py - CornerFeatureEngineer.calculate_elo_gap()

elo_gap = (elo_home - elo_away) / 100

Interpretación:
- Equipos con similar ELO = competitivo = más corners
- Diferencia grande = uno domina = menos corners
- Valores normales: -5 a +5

Ejemplos:
- Bayern (1840) vs Colonia (1650): gap = 1.9 (Bavaria domina)
- Manchester City (1850) vs Arsenal (1820): gap = 0.3 (muy competitivo)
```

### 4.5 Suma ELO

```python
# En master.py

elo_sum = (elo_home + elo_away) / 100

Interpretación:
- Suma total de calidad de ambos equipos
- Equipos de élite: 36+ (Barcelona vs Real Madrid)
- Equipos normales: 33-35 (Southampton vs Fulham)
- Suma alta = equipos ofensivos = más corners
```

---

## 5. VARIABLES DE CONTEXTO (Etapa del partido)

### 5.1 Tipo de Partido

```python
# En master.py - CornerFeatureEngineer.engineer_features()

# Derbis (misma ciudad)
derbis = {
    ('Manchester City', 'Manchester United'): 1,
    ('Barcelona', 'Espanyol'): 1,
    ('Real Madrid', 'Atletico Madrid'): 1,
    # ... más
}

# Clásicos (rivalidad histórica)
clasicos = {
    ('Barcelona', 'Real Madrid'): 1,
    ('Inter Milan', 'AC Milan'): 1,
    ('Bayern Munich', 'Borussia Dortmund'): 1,
    # ... más
}

is_derby = 1 si es derbi, 0 si no
is_clasico = 1 si es clásico, 0 si no
```

### 5.2 Importancia del Partido

```python
# Basado en:
# - Posición en tabla
# - Si es derbi/clásico
# - Etapa de la temporada

match_importance:
1 = Poco importante (últimos vs últimos)
2 = Normal
3 = Importante (champions)
4 = Muy importante (semifinal)
5 = Crítica (final, lucha descenso)
```

### 5.3 Etapa de la Temporada

```python
# Calculado desde la fecha del partido

season_stage:
"Inicio"    = Agosto-Noviembre (equipos sin ritmo)
"Mitad"     = Diciembre-Marzo (máxima competitividad)
"Final"     = Abril-Julio (equipos con ritmo)

Impacto en corners:
- Inicio: menos corners (equipos fríos)
- Mitad: más corners (competitividad)
- Final: muchos corners (presión por resultado)
```

### 5.4 Tipo de Competición

```python
# En nuestro modelo, actualmentes todos son:
competition_type = "Liga"

Sería:
"Liga"     = Competición de liga
"Copa"     = Copas nacionales (más agresivo = más corners)
"Europea"  = Champions/Europa League
"Amistoso" = Partidos preparatorios
```

---

## 6. VARIABLES CALCULADAS - FORMA Y CALIDAD

### 6.1 Precisión de Pases

```python
# Estimada desde (tiros en blanco / tiros totales)

pass_accuracy_home = (tiros_on_target / tiros_total) * 100

Rango: 65-90%
Interpretación:
- 60-70%: Equipo desorganizado = pierde balón = más corners
- 70-80%: Normal
- 80%+: Equipo ordenado = pocas pérdidas = menos corners
```

### 6.2 Forma Reciente

```python
# Media de puntos en últimos 5 partidos

recent_form_home = promedio(últimos_5_partidos)

Escala:
0 = 5 derrotas = 0 puntos/partido
1 = Forma neutra (mezcla W/D/L)
2 = Forma buena (2-3 victorias)
3 = Forma excelente = 5 victorias = 3 puntos/partido

Interpretación:
- Baja forma: equipo defensivo = pocos corners
- Alta forma: equipo ofensivo = muchos corners
```

---

## 7. RESUMEN COMPLETO: FLUJO DE DATOS

```
┌─────────────────────────────────────────────────────────┐
│            API football-data.org                         │
│  (1265 partidos × 6 ligas × 2 años)                     │
└──────────────┬──────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────┐
│       CSV: todas_las_ligas_2025.csv                      │
│  (Datos crudos: fecha, equipos, goles, corners, etc)   │
└──────────────┬──────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────┐
│    train_with_real_data.py                              │
│    ┌─────────────────────────────────────────────────┐  │
│    │ Para cada partido (i):                          │  │
│    │ 1. Extraer datos básicos (goles, tiros, etc)   │  │
│    │ 2. Buscar últimos 5 partidos de cada equipo    │  │
│    │ 3. Calcular promedios (corners_for, shots, etc)│  │
│    │ 4. Calcular índices (presión, sitio, pánico)  │  │
│    │ 5. Obtener ELO ratings                         │  │
│    │ 6. Detectar si es derbi/clásico                │  │
│    │ 7. Calcular etapa de temporada                 │  │
│    │ 8. Crear fila con todas las variables          │  │
│    └─────────────────────────────────────────────────┘  │
└──────────────┬──────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────┐
│    DataFrame con 35+ variables                          │
│  (corners_for, shots, crosses, pressure_index, etc)    │
└──────────────┬──────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────┐
│    XGBoost Model Training                               │
│    Input: 35+ variables                                 │
│    Output: corners_total (predicción)                  │
│    Splits: 80% entrenamiento, 20% testing              │
└──────────────┬──────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────┐
│    Model saved: corners_model_real_data.pkl             │
│    Ready para simple_predictor.py                       │
└─────────────────────────────────────────────────────────┘
```

---

## 8. TABLA DE TODAS LAS VARIABLES (35 variables)

### ENTRADA AL MODELO (35 variables)

| # | Variable | Origen | Rango | Cálculo |
|---|----------|--------|-------|---------|
| 1 | corners_for_home | CSV promedio 5 partidos | 4-10 | media(últimos_5) |
| 2 | corners_against_home | CSV promedio 5 partidos | 3-9 | media(últimos_5) |
| 3 | corners_for_away | CSV promedio 5 partidos | 3-8 | media(últimos_5) |
| 4 | corners_against_away | CSV promedio 5 partidos | 3-9 | media(últimos_5) |
| 5 | shots_home | CSV promedio 5 partidos | 10-18 | media(últimos_5) |
| 6 | shots_away | CSV promedio 5 partidos | 10-18 | media(últimos_5) |
| 7 | shots_on_target_home | CSV promedio 5 partidos | 3-8 | media(últimos_5) |
| 8 | shots_on_target_away | CSV promedio 5 partidos | 3-8 | media(últimos_5) |
| 9 | shots_blocked_home | CSV promedio 5 partidos | 2-8 | media(últimos_5) |
| 10 | shots_blocked_away | CSV promedio 5 partidos | 2-8 | media(últimos_5) |
| 11 | clearances_home | CSV promedio 5 partidos | 12-30 | media(últimos_5) |
| 12 | clearances_away | CSV promedio 5 partidos | 12-30 | media(últimos_5) |
| 13 | crosses_home | CSV promedio 5 partidos | 8-25 | media(últimos_5) |
| 14 | crosses_away | CSV promedio 5 partidos | 8-25 | media(últimos_5) |
| 15 | possession_final_third_home | CSV promedio 5 partidos | 35-65% | media(últimos_5) |
| 16 | possession_final_third_away | CSV promedio 5 partidos | 35-65% | media(últimos_5) |
| 17 | interceptions_home | CSV promedio 5 partidos | 6-15 | media(últimos_5) |
| 18 | interceptions_away | CSV promedio 5 partidos | 6-15 | media(últimos_5) |
| 19 | fouls_home | CSV promedio 5 partidos | 8-18 | media(últimos_5) |
| 20 | fouls_away | CSV promedio 5 partidos | 8-18 | media(últimos_5) |
| 21 | pressure_index_home | CALCULADO | 0-5 | (crosses_home × clearances_away) / 100 |
| 22 | pressure_index_away | CALCULADO | 0-5 | (crosses_away × clearances_home) / 100 |
| 23 | siege_ratio_home | CALCULADO | 0-8 | (possession_final_third_home × shots_blocked_away) / 100 |
| 24 | siege_ratio_away | CALCULADO | 0-8 | (possession_final_third_away × shots_blocked_home) / 100 |
| 25 | elo_gap | DATABASE + CALCULADO | -5 a +5 | (elo_home - elo_away) / 100 |
| 26 | elo_sum | DATABASE + CALCULADO | 30-40 | (elo_home + elo_away) / 100 |
| 27 | defensive_panic_home | CALCULADO | 0-4 | clearances_home / (interceptions_home + 1) |
| 28 | defensive_panic_away | CALCULADO | 0-4 | clearances_away / (interceptions_away + 1) |
| 29 | is_high_stakes | LÓGICA | 0 o 1 | 1 si es derbi/clásico |
| 30 | total_pressure_index | CALCULADO | 0-10 | pressure_index_home + pressure_index_away |
| 31 | total_siege_ratio | CALCULADO | 0-16 | siege_ratio_home + siege_ratio_away |
| 32 | pass_accuracy_home | ESTIMADO | 65-90% | shots_on_target / shots × 100 |
| 33 | pass_accuracy_away | ESTIMADO | 65-90% | shots_on_target / shots × 100 |
| 34 | recent_form_home | CALCULADO | 0-3 | media_puntos(últimos_5) |
| 35 | recent_form_away | CALCULADO | 0-3 | media_puntos(últimos_5) |

### SALIDA DEL MODELO (Lo que predice)

| Variable | Tipo | Rango | Significado |
|----------|------|-------|-------------|
| **corners_total** | Float | 2-25 | **PREDICCIÓN: Corners totales esperados** |

---

## 9. DÓNDE VER LOS DATOS

### 9.1 Ver datos descargados
```bash
# CSV con datos reales
cat todas_las_ligas_2025.csv | head -20

# Ver primeras 5 columnas y 10 filas
python3 -c "import pandas as pd; df = pd.read_csv('todas_las_ligas_2025.csv'); print(df.head(10))"
```

### 9.2 Ver variables calculadas durante entrenamiento
```bash
# Ejecutar con debug
python3 train_with_real_data.py 2>&1 | grep -i "variable\|feature\|shape"
```

### 9.3 Ver variables en predicción
```bash
python3 simple_predictor.py
# Selecciona equipo 1, equipo 2
# Verás todas las 35 variables con sus valores
```

---

## 10. FUENTES EXTERNAS

### 10.1 ELO Ratings (Base de datos interna)
```python
# En master.py - FootballDataExtractor.get_elo_rating()
# Valores iniciales para 32 equipos principales

elo_database = {
    'Manchester City': 1850,
    'Bayern Munich': 1840,
    'Real Madrid': 1880,
    'Barcelona': 1800,
    # ... 28 más
}
```

Estos son valores BASE. El modelo usa estos valores, NO se actualizan desde internet.

### 10.2 APIs Disponibles (pero no se usan actualmente)

```
1. API-FOOTBALL (api-football-v1.p.rapidapi.com)
   - Requiere API key
   - 100 requests/día gratis
   - Datos más detallados

2. football-data.org
   - USADA en nuestro proyecto
   - Libre sin API key
   - 10 requests/min
   - Datos: goles, corners, tiros, posesión

3. StatsBomb (StatsBomb API)
   - Datos muy detallados
   - De pago
   - Usada por equipos profesionales
```

---

## CONCLUSIÓN

**El modelo usa:**
- ✅ **Datos descargados reales** desde football-data.org (CSV)
- ✅ **Estadísticas calculadas** (promedios de 5 partidos)
- ✅ **Índices engineered** (presión, sitio, pánico)
- ✅ **Database local** (ELO ratings)
- ✅ **Lógica** (derbi, clásico, temporada)

**NO usa:**
- ❌ APIs en vivo para predicción (sería lento)
- ❌ Datos en tiempo real
- ❌ Modelos complejos (solo XGBoost)

Los datos descargados se almacenan localmente en **todas_las_ligas_2025.csv** para que puedas verlos y verificarlos en cualquier momento.
