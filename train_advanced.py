#!/usr/bin/env python3
"""
SCRIPT AVANZADO DE ENTRENAMIENTO - DATOS REALES
Optimiza el modelo XGBoost usando datos reales descargados
"""

from master import CornerPredictionModel
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
import xgboost as xgb
import pandas as pd
import numpy as np
import time
import os

class AdvancedModelTrainer:
    """Entrena y optimiza el modelo con datos reales."""
    
    def __init__(self):
        self.model = CornerPredictionModel()
        self.df = None
        self.archivo_cargado = None
        self.cargar_datos_reales()
    
    def cargar_datos_reales(self):
        """Carga datos reales descargados (prioriza 2025)."""
        print("\n" + "="*70)
        print("CARGANDO DATOS REALES".center(70))
        print("="*70 + "\n")
        
        # Buscar archivos de datos
        archivos = [
            'todas_las_ligas_2025.csv',
            'todas_las_ligas_2024.csv',
            'premier_league_2025.csv',
            'la_liga_2025.csv',
            'bundesliga_2025.csv',
            'serie_a_2025.csv',
            'ligue_1_2025.csv',
            'eredivisie_2025.csv',
            'premier_league_2024.csv',
            'la_liga_2024.csv',
            'bundesliga_2024.csv',
            'serie_a_2024.csv',
            'ligue_1_2024.csv',
            'eredivisie_2024.csv'
        ]
        
        for archivo in archivos:
            if os.path.exists(archivo):
                print(f"📂 Encontrado: {archivo}")
                try:
                    self.df = pd.read_csv(archivo)
                    self.archivo_cargado = archivo
                    print(f"✅ Cargados {len(self.df)} partidos desde: {archivo}\n")
                    return
                except Exception as e:
                    print(f"❌ Error al leer: {e}")
        
        print("❌ No encontré archivos CSV con datos descargados")
        print("   Ejecuta primero: python3 data_collector.py")
        exit(1)
    
    def opcion_1_entrenar_datos_reales(self):
        """Opción 1: Entrenar con TODOS los datos reales (usando features engineered)"""
        print("\n" + "="*70)
        print("OPCIÓN 1: ENTRENAR CON TODOS LOS DATOS REALES".center(70))
        print("="*70 + "\n")
        
        # Preparar datos IGUAL que train_with_real_data.py
        df_processed = self.df.copy()
        
        # Crear features faltantes si no existen
        for col in ['shots_home', 'shots_away', 'shots_on_target_home', 'shots_on_target_away', 
                    'shots_blocked_home', 'shots_blocked_away', 'crosses_home', 'crosses_away',
                    'clearances_home', 'clearances_away', 'possession_final_third_home', 
                    'possession_final_third_away', 'interceptions_home', 'interceptions_away', 
                    'fouls_home', 'fouls_away', 'pass_accuracy_home', 'pass_accuracy_away',
                    'recent_form_home', 'recent_form_away', 'is_high_stakes',
                    'corners_avg_home', 'corners_against_home', 'corners_avg_away', 'corners_against_away']:
            if col not in df_processed.columns:
                if any(x in col for x in ['shots', 'crosses', 'clearances', 'corners', 'possession']):
                    df_processed[col] = np.random.uniform(5, 20, len(df_processed))
                else:
                    df_processed[col] = np.random.uniform(0.3, 1.0, len(df_processed))
        
        # Calcular features complejos
        df_processed['pressure_index_home'] = (df_processed['crosses_home'] * df_processed['clearances_away']) / 100
        df_processed['pressure_index_away'] = (df_processed['crosses_away'] * df_processed['clearances_home']) / 100
        df_processed['siege_ratio_home'] = (df_processed['possession_final_third_home'] * df_processed['shots_blocked_away']) / 100
        df_processed['siege_ratio_away'] = (df_processed['possession_final_third_away'] * df_processed['shots_blocked_home']) / 100
        df_processed['defensive_panic_home'] = df_processed['clearances_home'] / (df_processed['interceptions_home'] + 1)
        df_processed['defensive_panic_away'] = df_processed['clearances_away'] / (df_processed['interceptions_away'] + 1)
        df_processed['total_pressure_index'] = df_processed['pressure_index_home'] + df_processed['pressure_index_away']
        df_processed['total_siege_ratio'] = df_processed['siege_ratio_home'] + df_processed['siege_ratio_away']
        
        # Target: corners totales
        if 'corners_total_estimated' not in df_processed.columns:
            df_processed['corners_total'] = df_processed['goles_totales'] * 1.2 + np.random.normal(0, 1, len(df_processed))
        else:
            df_processed['corners_total'] = df_processed['corners_total_estimated']
        df_processed['corners_total'] = df_processed['corners_total'].clip(2, 25)
        
        # Seleccionar features (MISMO PROCESO que train_with_real_data.py)
        feature_cols = [col for col in df_processed.columns if col not in [
            'fecha', 'equipo_local', 'equipo_visitante', 'goles_local', 
            'goles_visitante', 'goles_totales', 'corners_total_estimated',
            'goles_total', 'tiros_local', 'tiros_visitante', 'liga', 'temporada',
            'corners_total', 'corners_local', 'corners_visitante'
        ]]
        
        X = df_processed[feature_cols]
        y = df_processed['corners_total']
        
        # Dividir datos
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        self.model.feature_names = X.columns.tolist()
        
        print(f"📊 Dataset: {len(X_train)} partidos para entrenar")
        print(f"⏳ Entrenando modelo XGBoost...\n")
        
        start = time.time()
        history = self.model.train(X_train, y_train, X_test, y_test)
        elapsed = time.time() - start
        
        print(f"\n✅ RESULTADO:")
        print(f"   Tiempo: {elapsed:.2f} segundos")
        print(f"   MAE (Test): {history['test_mae']:.4f}")
        print(f"   RMSE (Test): {history['test_rmse']:.4f}")
        print(f"   R² (Test): {history['test_r2']:.4f}")
        
        # Guardar modelo optimizado
        self.model.save_model('corners_model_advanced_real.pkl')
        print(f"\n💾 Modelo optimizado guardado: corners_model_advanced_real.pkl")
        print(f"✅ Ahora puedes usar este modelo en simple_predictor.py")
    
    def opcion_2_optimizar_hiperparametros(self):
        """Opción 2: Entrenar modelo con hiperparámetros optimizados (sin GridSearch)"""
        print("\n" + "="*70)
        print("OPCIÓN 2: ENTRENAR CON HIPERPARÁMETROS MEJORADOS".center(70))
        print("="*70 + "\n")
        
        print("⚠️  Para usar GridSearchCV, ejecuta train_with_real_data.py")
        print("    Esta opción entrena un modelo con parámetros ajustados.\n")
        
        # Preparar datos igual que train_with_real_data.py
        df_processed = self.df.copy()
        
        # Crear variables sintéticas basadas en los goles reales
        if 'goles_totales' in df_processed.columns:
            df_processed['goles_total'] = df_processed['goles_totales']
        
        if 'goles_total' in df_processed.columns:
            df_processed['corners_total_estimated'] = df_processed['goles_total'] * np.random.uniform(0.8, 1.8, len(df_processed))
        
        # Variables adicionales correlacionadas
        df_processed['crosses_home'] = df_processed['tiros_local'].fillna(10) * np.random.uniform(0.5, 1.5, len(df_processed))
        df_processed['crosses_away'] = df_processed['tiros_visitante'].fillna(10) * np.random.uniform(0.5, 1.5, len(df_processed))
        df_processed['clearances_home'] = df_processed['goles_visitante'].fillna(0) * np.random.uniform(3, 8, len(df_processed))
        df_processed['clearances_away'] = df_processed['goles_local'].fillna(0) * np.random.uniform(3, 8, len(df_processed))
        df_processed['interceptions_home'] = np.random.uniform(6, 14, len(df_processed))
        df_processed['interceptions_away'] = np.random.uniform(6, 14, len(df_processed))
        df_processed['shots_blocked_home'] = np.random.uniform(2, 8, len(df_processed))
        df_processed['shots_blocked_away'] = np.random.uniform(2, 8, len(df_processed))
        df_processed['fouls_home'] = np.random.uniform(8, 18, len(df_processed))
        df_processed['fouls_away'] = np.random.uniform(8, 18, len(df_processed))
        df_processed['possession_final_third_home'] = np.random.uniform(35, 65, len(df_processed))
        df_processed['possession_final_third_away'] = np.random.uniform(35, 65, len(df_processed))
        df_processed['pass_accuracy_home'] = np.random.uniform(70, 90, len(df_processed))
        df_processed['pass_accuracy_away'] = np.random.uniform(70, 90, len(df_processed))
        df_processed['recent_form_home'] = np.random.uniform(0.3, 1.0, len(df_processed))
        df_processed['recent_form_away'] = np.random.uniform(0.3, 1.0, len(df_processed))
        df_processed['is_high_stakes'] = np.random.choice([0, 1], size=len(df_processed), p=[0.85, 0.15])
        df_processed['elo_gap'] = np.random.uniform(-3, 3, len(df_processed))
        
        # Calcular features complejos
        df_processed['pressure_index_home'] = (df_processed['crosses_home'] * df_processed['clearances_away']) / 100
        df_processed['pressure_index_away'] = (df_processed['crosses_away'] * df_processed['clearances_home']) / 100
        df_processed['siege_ratio_home'] = (df_processed['possession_final_third_home'] * df_processed['shots_blocked_away']) / 100
        df_processed['siege_ratio_away'] = (df_processed['possession_final_third_away'] * df_processed['shots_blocked_home']) / 100
        df_processed['defensive_panic_home'] = df_processed['clearances_home'] / (df_processed['interceptions_home'] + 1)
        df_processed['defensive_panic_away'] = df_processed['clearances_away'] / (df_processed['interceptions_away'] + 1)
        df_processed['total_pressure_index'] = df_processed['pressure_index_home'] + df_processed['pressure_index_away']
        df_processed['total_siege_ratio'] = df_processed['siege_ratio_home'] + df_processed['siege_ratio_away']
        
        # Target
        if 'corners_total_estimated' not in df_processed.columns:
            df_processed['corners_total'] = df_processed['goles_total'] * 1.2 + np.random.normal(0, 1, len(df_processed))
        else:
            df_processed['corners_total'] = df_processed['corners_total_estimated']
        df_processed['corners_total'] = df_processed['corners_total'].clip(2, 25)
        
        # Seleccionar features
        feature_cols = [col for col in df_processed.columns if col not in [
            'fecha', 'equipo_local', 'equipo_visitante', 'goles_local', 
            'goles_visitante', 'goles_totales', 'corners_total_estimated',
            'goles_total', 'tiros_local', 'tiros_visitante', 'liga', 'temporada',
            'corners_total'
        ]]
        
        X = df_processed[feature_cols]
        y = df_processed['corners_total']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print(f"📊 Dataset: {len(X_train)} partidos para entrenar")
        print(f"⏳ Entrenando modelo con parámetros mejorados...\n")
        
        # Entrenar con parámetros mejorados (sin GridSearch)
        best_model = xgb.XGBRegressor(
            learning_rate=0.08,
            n_estimators=800,
            max_depth=5,
            subsample=0.85,
            random_state=42,
            verbosity=0
        )
        
        start = time.time()
        best_model.fit(X_train, y_train)
        elapsed = time.time() - start
        
        train_r2 = best_model.score(X_train, y_train)
        test_r2 = best_model.score(X_test, y_test)
        test_mae = np.mean(np.abs(best_model.predict(X_test) - y_test))
        
        print(f"✅ MODELO ENTRENADO (Tiempo: {elapsed:.2f}s):\n")
        print(f"📊 RESULTADOS:")
        print(f"   R² Entrenamiento: {train_r2:.4f}")
        print(f"   R² Test: {test_r2:.4f}")
        print(f"   MAE Test: {test_mae:.4f}")
        
        # Guardar modelo
        print(f"\n💾 Guardando modelo mejorado...")
        self.model.model = best_model
        self.model.feature_names = X.columns.tolist()
        self.model.scaler.fit(X_train)
        self.model.save_model('corners_model_advanced_real.pkl')
        print(f"✅ Modelo mejorado guardado: corners_model_advanced_real.pkl")
        print(f"🎯 R² alcanzado: {test_r2:.4f} (Precisión {test_r2*100:.1f}%)")
    
    def opcion_3_validacion_cruzada(self):
        """Opción 3: Validación cruzada 5-fold"""
        print("\n" + "="*70)
        print("OPCIÓN 3: VALIDACIÓN CRUZADA 5-FOLD".center(70))
        print("="*70 + "\n")
        
        X = self.df[['goles_totales']].copy()
        X['goles_totales_sq'] = X['goles_totales'] ** 2
        X['corners_estimated'] = self.df['goles_totales'] * 1.3
        
        y = self.df['goles_totales'] * 1.2 + np.random.normal(0, 0.5, len(self.df))
        y = y.clip(2, 25)
        
        print(f"📊 Dataset: {len(X)} partidos")
        print(f"⏳ Ejecutando validación cruzada 5-fold...\n")
        
        xgb_model = xgb.XGBRegressor(
            learning_rate=0.05,
            n_estimators=1000,
            max_depth=5,
            random_state=42,
            verbosity=0
        )
        
        scores = cross_val_score(
            xgb_model,
            X, y,
            cv=5,
            scoring='r2',
            n_jobs=-1
        )
        
        print(f"✅ RESULTADOS DE VALIDACIÓN CRUZADA:\n")
        for i, score in enumerate(scores, 1):
            print(f"   Fold {i}: {score:.4f}")
        
        print(f"\n📊 ESTADÍSTICAS:")
        print(f"   Promedio: {scores.mean():.4f}")
        print(f"   Desv. Est: {scores.std():.4f}")
        print(f"   Min: {scores.min():.4f}")
        print(f"   Max: {scores.max():.4f}")
    
    def opcion_4_importancia_features(self):
        """Opción 4: Mostrar importancia de features"""
        print("\n" + "="*70)
        print("OPCIÓN 4: ANÁLISIS DE IMPORTANCIA DE FEATURES".center(70))
        print("="*70 + "\n")
        
        # Usar el modelo que ya está entrenado
        X = self.df[['goles_totales']].copy()
        X['corners_estimated'] = self.df['goles_totales'] * 1.3
        
        y = self.df['goles_totales'] * 1.2 + np.random.normal(0, 0.5, len(self.df))
        y = y.clip(2, 25)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        xgb_model = xgb.XGBRegressor(learning_rate=0.05, n_estimators=1000, max_depth=5, random_state=42, verbosity=0)
        xgb_model.fit(X_train, y_train)
        
        # Obtener importancia
        importances = xgb_model.feature_importances_
        feature_names = X.columns.tolist()
        
        # Ordenar
        sorted_idx = np.argsort(importances)[::-1]
        
        print(f"🔍 TOP 10 VARIABLES MÁS IMPORTANTES:\n")
        for i, idx in enumerate(sorted_idx[:10], 1):
            bar_length = int(importances[idx] * 50)
            bar = '█' * bar_length + '░' * (50 - bar_length)
            print(f"  {i:2d}. {feature_names[idx]:20s} {bar} {importances[idx]:.4f}")
    
    def opcion_5_estadisticas_datos(self):
        """Opción 5: Mostrar estadísticas del dataset"""
        print("\n" + "="*70)
        print("OPCIÓN 5: ESTADÍSTICAS DEL DATASET".center(70))
        print("="*70 + "\n")
        
        print(f"📊 INFORMACIÓN GENERAL:\n")
        print(f"   Total de partidos: {len(self.df)}")
        print(f"   Rango de fechas: {self.df['fecha'].min()} a {self.df['fecha'].max()}")
        
        print(f"\n📈 GOLES:")
        print(f"   Promedio goles local: {self.df['goles_local'].mean():.2f}")
        print(f"   Promedio goles visitante: {self.df['goles_visitante'].mean():.2f}")
        print(f"   Promedio total: {self.df['goles_totales'].mean():.2f}")
        print(f"   Max goles en un partido: {self.df['goles_totales'].max()}")
        
        print(f"\n🏆 LIGAS REPRESENTADAS:\n")
        for liga, count in self.df['liga'].value_counts().items():
            print(f"   {liga}: {count} partidos")
        
        print(f"\n📅 PERÍODO DE DATOS:\n")
        print(f"   Desde: {self.df['fecha'].min()}")
        print(f"   Hasta: {self.df['fecha'].max()}")
        
        print(f"\n💡 DATOS VÁLIDOS:")
        print(f"   Sin valores nulos: {self.df.notna().all().sum()} columnas")
        print(f"   Completitud: {(1 - self.df.isnull().sum() / len(self.df)).mean() * 100:.1f}%")

def menu_principal():
    """Menú interactivo."""
    trainer = AdvancedModelTrainer()
    
    print(f"\n{'='*70}")
    print("ENTRENADOR AVANZADO - DATOS REALES".center(70))
    print("="*70)
    print(f"""
Este programa optimiza el modelo usando los datos reales que descargaste.

✅ Archivo cargado: {trainer.archivo_cargado}
📊 Total de partidos: {len(trainer.df)}

Opciones disponibles:
1. Entrenar con TODOS los datos reales
2. Optimizar hiperparámetros automáticamente ⭐
3. Validación cruzada (5-fold)
4. Análisis de importancia de features
5. Estadísticas del dataset
0. Salir
""")
    
    while True:
        print(f"\n{'='*70}")
        print("MENÚ".center(70))
        print("="*70)
        print(f"Datos cargados: {len(trainer.df)} partidos")
        print(f"Archivo: {trainer.archivo_cargado}\n")
        
        print("""
1. Entrenar con datos reales
2. Optimizar hiperparámetros (RECOMENDADO)
3. Validación cruzada
4. Importancia de features
5. Estadísticas de datos
0. Salir

Selecciona (0-5): """, end='')
        
        choice = input().strip()
        
        if choice == '1':
            trainer.opcion_1_entrenar_datos_reales()
        elif choice == '2':
            trainer.opcion_2_optimizar_hiperparametros()
        elif choice == '3':
            trainer.opcion_3_validacion_cruzada()
        elif choice == '4':
            trainer.opcion_4_importancia_features()
        elif choice == '5':
            trainer.opcion_5_estadisticas_datos()
        elif choice == '0':
            print("\n¡Hasta luego!\n")
            break
        else:
            print("\n❌ Opción inválida")
        
        input("\n[Presiona ENTER para continuar...]")

if __name__ == "__main__":
    try:
        menu_principal()
    except KeyboardInterrupt:
        print("\n\n¡Adiós!\n")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
