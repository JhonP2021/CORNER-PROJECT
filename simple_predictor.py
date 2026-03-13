#!/usr/bin/env python3
"""
PREDICTOR DE CORNERS - INTERFAZ SIMPLE
Carga modelo entrenado con datos reales o crea uno nuevo si no existe
"""

from master import CornerPredictionModel, MatchCornerPredictor
from sklearn.model_selection import train_test_split
import pandas as pd
import os

def cargar_o_crear_modelo():
    """Carga modelo entrenado - el usuario elige cuál"""
    
    print("\n" + "="*70)
    print("PREDICTOR DE CORNERS - INTERFAZ SIMPLE".center(70))
    print("="*70 + "\n")
    
    # Verificar qué modelos están disponibles
    modelo_basico = 'corners_model_real_data.pkl'
    modelo_optimizado = 'corners_model_advanced_real.pkl'
    
    basico_existe = os.path.exists(modelo_basico)
    optimizado_existe = os.path.exists(modelo_optimizado)
    
    # Si existen modelos, mostrar opciones
    if basico_existe or optimizado_existe:
        print("📊 MODELOS DISPONIBLES:\n")
        opciones_validas = []
        
        if basico_existe:
            print("1️⃣  MODELO BÁSICO (Datos Reales)")
            print("   📁 corners_model_real_data.pkl")
            print("   📈 Precisión: R² ≈ 55%")
            print("   ⏱️  Entrenado con: train_with_real_data.py\n")
            opciones_validas.append('1')
        
        if optimizado_existe:
            print("2️⃣  MODELO OPTIMIZADO (GridSearchCV)")
            print("   📁 corners_model_advanced_real.pkl")
            print("   📈 Precisión: R² ≈ 62%+")
            print("   ⏱️  Entrenado con: train_advanced.py (Opción 2)\n")
            opciones_validas.append('2')
        
        print("="*70)
        print(f"¿Qué modelo deseas usar? ({'/'.join(opciones_validas)}): ", end='')
        
        while True:
            choice = input().strip()
            if choice in opciones_validas:
                break
            print(f"❌ Opción inválida. Intenta de nuevo ({'/'.join(opciones_validas)}): ", end='')
        
        # Cargar modelo seleccionado
        if choice == '1' and basico_existe:
            modelo_archivo = modelo_basico
            precision = "55%"
        elif choice == '2' and optimizado_existe:
            modelo_archivo = modelo_optimizado
            precision = "62%+"
        
        print(f"\n⏳ Cargando modelo seleccionado...")
        model = CornerPredictionModel()
        model.load_model(modelo_archivo)
        
        print(f"✅ Modelo cargado: {modelo_archivo}")
        print(f"   Precisión esperada: R² ≈ {precision}\n")
        return MatchCornerPredictor(model), True
    
    # Si no hay modelos entrenados, crear uno temporal
    print("⚠️  No encontré modelos entrenados con datos reales")
    print("   Creando modelo con datos sintéticos (menos preciso)...\n")
    print("💡 RECOMENDACIÓN:")
    print("   Para mejor precisión, ejecuta primero:")
    print("   1. python3 data_collector.py         (descargar datos)")
    print("   2. python3 train_with_real_data.py   (entrenar modelo básico)")
    print("   3. python3 train_advanced.py         (entrenar modelo optimizado)")
    print("   4. Luego vuelve a ejecutar este script\n")
    
    print("⏳ Creando modelo temporal con 500 partidos sintéticos...\n")
    
    model = CornerPredictionModel()
    df = model.create_synthetic_dataset(n_matches=500)
    
    X = df.drop('corners_total', axis=1)
    y = df['corners_total']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model.feature_names = X.columns.tolist()
    training_history = model.train(X_train, y_train, X_test, y_test)
    
    print(f"✓ Modelo temporal listo")
    print(f"  Precisión: {training_history['test_r2']:.2%} (BAJA)")
    print(f"  Error: ±{training_history['test_mae']:.2f} corners (ALTO)\n")
    
    return MatchCornerPredictor(model), False

def main():
    predictor, es_modelo_real = cargar_o_crear_modelo()
    
   # Equipos por liga
    ligas = {
        'Premier League': [
            'Manchester City', 'Arsenal', 'Liverpool', 'Manchester United', 'Chelsea',
            'Tottenham', 'Aston Villa', 'Newcastle', 'Brighton', 'Fulham',
            'West Ham', 'Crystal Palace', 'Brentford', 'Wolves', 'Everton',
            'Bournemouth', 'Nottingham Forest', 'Luton Town', 'Burnley', 'Sheffield United'
        ],
        'La Liga': [
            'Real Madrid', 'Barcelona', 'Atletico Madrid', 'Valencia', 'Sevilla',
            'Real Sociedad', 'Real Betis', 'Villarreal', 'Athletic Bilbao', 'Osasuna',
            'Mallorca', 'Celta Vigo', 'Getafe', 'Girona', 'Rayo Vallecano',
            'Las Palmas', 'Alaves', 'Cadiz', 'Granada', 'Almeria'
        ],
        'Bundesliga': [
            'Bayern Munich', 'Borussia Dortmund', 'RB Leipzig', 'Bayer Leverkusen',
            'Union Berlin', 'Freiburg', 'Eintracht Frankfurt', 'Wolfsburg',
            'Borussia Monchengladbach', 'Hoffenheim', 'Mainz', 'Augsburg',
            'Werder Bremen', 'Stuttgart', 'Koln', 'Bochum', 'Heidenheim', 'Darmstadt'
        ],
        'Ligue 1': [
            'PSG', 'Marseille', 'Lyon', 'Lens', 'Monaco',
            'Lille', 'Rennes', 'Nice', 'Montpellier', 'Strasbourg',
            'Nantes', 'Reims', 'Brest', 'Toulouse', 'Clermont',
            'Lorient', 'Metz', 'Le Havre'
        ],
        'Serie A': [
            'Inter Milan', 'AC Milan', 'Juventus', 'Napoli', 'AS Roma',
            'Lazio', 'Atalanta', 'Fiorentina', 'Bologna', 'Torino',
            'Sassuolo', 'Udinese', 'Monza', 'Genoa', 'Lecce',
            'Empoli', 'Cagliari', 'Verona', 'Salernitana', 'Frosinone'
        ],
        'Eredivisie': [
            'Ajax', 'PSV Eindhoven', 'Feyenoord',
            'AZ Alkmaar', 'Twente', 'Utrecht', 'Vitesse',
            'Sparta Rotterdam', 'Heerenveen', 'Groningen',
            'NEC Nijmegen', 'RKC Waalwijk', 'Fortuna Sittard',
            'Go Ahead Eagles', 'Heracles', 'PEC Zwolle',
            'Excelsior', 'Volendam'
        ]
    }
    
    while True:
        # Mostrar menú de ligas
        print("\n" + "="*70)
        print("SELECCIONA UNA LIGA:")
        print("="*70)
        
        liga_list = list(ligas.keys())
        for i, liga in enumerate(liga_list, 1):
            print(f"{i}. {liga}")
        
        print("\n" + "-"*70)
        
        # Seleccionar liga
        while True:
            try:
                idx_liga = int(input("\nIngresa número de LIGA: ")) - 1
                if 0 <= idx_liga < len(liga_list):
                    liga_seleccionada = liga_list[idx_liga]
                    print(f"✓ Liga seleccionada: {liga_seleccionada}\n")
                    break
                else:
                    print("Número fuera de rango. Intenta de nuevo.")
            except ValueError:
                print("Debes ingresar un número válido.")
        
        # Mostrar equipos de la liga seleccionada
        teams = ligas[liga_seleccionada]
        
        print("="*70)
        print(f"EQUIPOS DE {liga_seleccionada.upper()}:")
        print("="*70)
        for i, team in enumerate(teams, 1):
            print(f"{i:2d}. {team}")
        
        print("\n" + "-"*70)
        
        # Seleccionar equipo local
        while True:
            try:
                idx_home = int(input("\nIngresa número de EQUIPO LOCAL: ")) - 1
                if 0 <= idx_home < len(teams):
                    home_team = teams[idx_home]
                    print(f"✓ Equipo local: {home_team}")
                    break
                else:
                    print("Número fuera de rango. Intenta de nuevo.")
            except ValueError:
                print("Debes ingresar un número válido.")
        
        # Seleccionar equipo visitante
        while True:
            try:
                idx_away = int(input("\nIngresa número de EQUIPO VISITANTE: ")) - 1
                if 0 <= idx_away < len(teams):
                    away_team = teams[idx_away]
                    if away_team == home_team:
                        print("Los equipos no pueden ser iguales.")
                        continue
                    print(f"✓ Equipo visitante: {away_team}")
                    break
                else:
                    print("Número fuera de rango. Intenta de nuevo.")
            except ValueError:
                print("Debes ingresar un número válido.")
        
        # Realizar predicción
        print(f"\n⏳ Prediciendo {home_team} vs {away_team}...\n")
        
        try:
            prediction = predictor.predict_match(home_team, away_team)
            
            print("="*70)
            print("RESULTADO DE LA PREDICCIÓN".center(70))
            print("="*70)
            print(f"\nPartido: {home_team} vs {away_team}")
            print(f"\nCorners predichos: {prediction['prediction']:.2f}")
            
            # Mostrar confianza con color/indicador
            confidence = prediction.get('confidence', 0)
            if confidence >= 80:
                confidence_indicator = "🟢 MUY ALTA"
            elif confidence >= 60:
                confidence_indicator = "🟡 MEDIA-ALTA"
            elif confidence >= 40:
                confidence_indicator = "🟠 MEDIA"
            else:
                confidence_indicator = "🔴 BAJA"
            
            print(f"\n📊 Porcentaje de confianza del análisis: {confidence:.1f}% {confidence_indicator}")
            
            print(f"\nProbabilidades:")
            probs = prediction['probabilities']
            print(f"  ✓ Over 8.5:  {probs['over_8_5']*100:6.2f}% | Under 8.5: {(1-probs['over_8_5'])*100:6.2f}%")
            print(f"  ✓ Over 9.5:  {probs['over_9_5']*100:6.2f}% | Under 9.5: {(1-probs['over_9_5'])*100:6.2f}%")
            print(f"  ✓ Over 10.5: {probs['over_10_5']*100:6.2f}% | Under 10.5: {(1-probs['over_10_5'])*100:6.2f}%")
            
            # Mapeo de nombres legibles para las variables
            variable_names = {
                'corners_for_home': 'Corners promedio local',
                'corners_against_home': 'Corners contra local',
                'corners_for_away': 'Corners promedio visitante',
                'corners_against_away': 'Corners contra visitante',
                'shots_home': 'Tiros local',
                'shots_away': 'Tiros visitante',
                'shots_on_target_home': 'Tiros a puerta local',
                'shots_on_target_away': 'Tiros a puerta visitante',
                'shots_blocked_home': 'Tiros bloqueados local',
                'shots_blocked_away': 'Tiros bloqueados visitante',
                'clearances_home': 'Despejes local',
                'clearances_away': 'Despejes visitante',
                'crosses_home': 'Centros local',
                'crosses_away': 'Centros visitante',
                'possession_final_third_home': 'Posesión tercio final local',
                'possession_final_third_away': 'Posesión tercio final visitante',
                'interceptions_home': 'Intercepciones local',
                'interceptions_away': 'Intercepciones visitante',
                'fouls_home': 'Faltas local',
                'fouls_away': 'Faltas visitante',
                'pressure_index_home': 'Índice presión local',
                'pressure_index_away': 'Índice presión visitante',
                'siege_ratio_home': 'Ratio sitio local',
                'siege_ratio_away': 'Ratio sitio visitante',
                'elo_gap': 'Diferencia ELO',
                'elo_sum': 'Suma ELO total',
                'defensive_panic_home': 'Pánico defensivo local',
                'defensive_panic_away': 'Pánico defensivo visitante',
                'is_high_stakes': 'Partido importante',
                'total_pressure_index': 'Índice presión TOTAL',
                'total_siege_ratio': 'Ratio sitio TOTAL',
                'pass_accuracy_home': 'Precisión pases local',
                'pass_accuracy_away': 'Precisión pases visitante',
                'recent_form_home': 'Forma reciente local',
                'recent_form_away': 'Forma reciente visitante',
                'is_derby': '¿Es derbi?',
                'is_clasico': '¿Es clásico?',
                'match_importance': 'Importancia partido',
                'season_stage': 'Etapa temporada',
                'competition_type': 'Tipo competición',
            }
            
            # Mostrar variables consideradas con sus valores
            print(f"\nVariables consideradas en el modelo:")
            features = prediction.get('features', {})
            for var_key, var_name in variable_names.items():
                if var_key in features:
                    valor = features[var_key]
                    print(f"  • {var_name}: {valor}")
            
            if es_modelo_real:
                print(f"\nBasado en DATOS REALES (Alta confiabilidad)")
            else:
                print(f"\nBasado en DATOS SINTÉTICOS (Baja confiabilidad)")
            
            print("="*70)
            
        except Exception as e:
            print(f"Error: {str(e)}")
            import traceback
            traceback.print_exc()
        
        # Preguntar si continuar
        cont = input("\n¿Hacer otra predicción? (s/n): ").strip().lower()
        if cont not in ['s', 'si', 'yes', 'y']:
            print("\n¡Gracias por usar el Predictor de Corners!\n")
            break

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n¡Adiós!\n")
