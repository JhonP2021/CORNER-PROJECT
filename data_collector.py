#!/usr/bin/env python3
"""
RECOLECTOR DE DATOS REALES DESDE APIs
Descarga datos históricos de partidos para entrenar el modelo
"""

import requests
import pandas as pd
import json
from datetime import datetime, timedelta
import time
import os

class RealDataCollector:
    """Recolecta datos reales de APIs gratuitas de fútbol."""
    
    def __init__(self):
        # API football-data.org (GRATIS - requiere registro)
        self.api_key_football_data = os.getenv('FOOTBALL_DATA_API_KEY', '29bf2f7db31f4a15a592fa023d233fae')
        self.base_url_football = "https://api.football-data.org/v4"
        
        # Diccionario de códigos de ligas
        self.league_codes = {
            'PL': 'Premier League (2023-24)',
            'PD': 'La Liga (2023-24)',
            'BL1': 'Bundesliga (2023-24)',
            'SA': 'Serie A (2023-24)',
            'FL1': 'Ligue 1 (2023-24)',
            'ED': 'Eredivisie (2023-24)',
        }
    
    def get_matches(self, league_code='PL', season=2024):
        """
        Descarga partidos de una liga usando football-data.org API.
        
        Parámetros:
        -----------
        league_code : str
            Código de liga (PL, PD, BL1, SA, FL1, ED)
        season : int
            Año de temporada
        
        Retorna:
        --------
        pd.DataFrame : Datos de partidos
        """
        
        print(f"\n{'='*70}")
        print(f"⏳ Descargando partidos de {self.league_codes.get(league_code, league_code)}...")
        print(f"   Temporada solicitada: {season}")
        print(f"{'='*70}\n")
        
        headers = {'X-Auth-Token': self.api_key_football_data}
        url = f"{self.base_url_football}/competitions/{league_code}/matches"
        
        try:
            # Parámetro de temporada
            params = {'season': season}
            
            print(f"🔗 Conectando a API: {url}")
            print(f"   Con parámetro season={season}")
            response = requests.get(url, headers=headers, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            if 'matches' not in data:
                print(f"❌ Error: No se encontraron partidos")
                print(f"Respuesta: {data}")
                return None
            
            matches = data['matches']
            print(f"✅ Se obtuvieron {len(matches)} partidos\n")
            
            # Procesar datos
            processed_data = []
            finished_count = 0
            
            for match in matches:
                if match['status'] == 'FINISHED':
                    finished_count += 1
                    
                    home_team = match['homeTeam']['name']
                    away_team = match['awayTeam']['name']
                    home_goals = match['score']['fullTime']['home']
                    away_goals = match['score']['fullTime']['away']
                    date = match['utcDate']
                    
                    # Extraer datos de estadísticas si disponibles
                    home_shots = match.get('homeTeam', {}).get('shots')
                    away_shots = match.get('awayTeam', {}).get('shots')
                    
                    # Detectar automáticamente el año del partido
                    match_year = int(date.split('-')[0])
                    
                    processed_data.append({
                        'fecha': date,
                        'equipo_local': home_team,
                        'equipo_visitante': away_team,
                        'goles_local': home_goals,
                        'goles_visitante': away_goals,
                        'goles_totales': home_goals + away_goals,
                        'tiros_local': home_shots,
                        'tiros_visitante': away_shots,
                        'liga': league_code,
                        'temporada': match_year,  # Usar el año real del partido
                    })
            
            print(f"📊 Partidos procesados: {finished_count}/{len(matches)}")
            print(f"✅ Datos listos para usar\n")
            
            df = pd.DataFrame(processed_data)
            return df
        
        except requests.exceptions.Timeout:
            print("❌ Error: Tiempo de conexión agotado")
            return None
        except requests.exceptions.RequestException as e:
            print(f"❌ Error de conexión: {e}")
            return None
        except Exception as e:
            print(f"❌ Error al procesar datos: {e}")
            return None
    
    def get_team_stats(self, team_name):
        """Obtiene estadísticas de un equipo."""
        print(f"\n{'='*70}")
        print(f"⏳ Buscando estadísticas de {team_name}...")
        print(f"{'='*70}\n")
        
        headers = {'X-Auth-Token': self.api_key_football_data}
        
        try:
            # Buscar equipo
            url = f"{self.base_url_football}/teams"
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            teams = response.json()['teams']
            
            team_id = None
            for team in teams:
                if team_name.lower() in team['name'].lower():
                    team_id = team['id']
                    print(f"✅ Equipo encontrado: {team['name']}")
                    break
            
            if not team_id:
                print(f"❌ Equipo '{team_name}' no encontrado")
                return None
            
            # Obtener últimos 10 partidos
            url = f"{self.base_url_football}/teams/{team_id}/matches"
            response = requests.get(
                url,
                headers=headers,
                params={'limit': 10, 'status': 'FINISHED'},
                timeout=10
            )
            response.raise_for_status()
            
            matches = response.json()['matches']
            
            # Calcular estadísticas
            goals_for = 0
            goals_against = 0
            total_matches = 0
            
            for match in matches:
                if match['homeTeam']['id'] == team_id:
                    goals_for += match['score']['fullTime']['home']
                    goals_against += match['score']['fullTime']['away']
                else:
                    goals_for += match['score']['fullTime']['away']
                    goals_against += match['score']['fullTime']['home']
                total_matches += 1
            
            stats = {
                'Equipo': team_name,
                'Partidos': total_matches,
                'Goles a favor': goals_for,
                'Goles en contra': goals_against,
                'Promedio goles': round(goals_for / total_matches, 2) if total_matches > 0 else 0,
                'Promedio en contra': round(goals_against / total_matches, 2) if total_matches > 0 else 0,
            }
            
            print(f"\n📊 ESTADÍSTICAS:\n")
            for key, value in stats.items():
                print(f"  {key:25s}: {value}")
            
            return stats
        
        except requests.exceptions.RequestException as e:
            print(f"❌ Error de conexión: {e}")
            return None
        except Exception as e:
            print(f"❌ Error: {e}")
            return None
    
    def descargar_multiples_ligas(self, season=2024):
        """Descarga datos de todas las principales ligas."""
        print(f"\n{'='*70}")
        print(f"⏳ DESCARGANDO TODAS LAS LIGAS (Temporada {season})...".center(70))
        print(f"{'='*70}\n")
        
        all_data = []
        
        for league_code, league_name in self.league_codes.items():
            print(f"\n📥 Descargando {league_name}...")
            df = self.get_matches(league_code, season)
            
            if df is not None and not df.empty:
                all_data.append(df)
                print(f"   ✅ {len(df)} partidos descargados")
            else:
                print(f"   ⚠️  No se pudieron descargar datos")
            
            # Esperar entre requests para no saturar la API
            time.sleep(2)
        
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            print(f"\n{'='*70}")
            print(f"✅ TOTAL: {len(combined_df)} partidos de {len(all_data)} ligas")
            print(f"{'='*70}\n")
            return combined_df
        else:
            print("\n❌ No se descargaron datos")
            return None
    
    def guardar_csv(self, df, filename):
        """Guarda datos en CSV."""
        if df is not None and not df.empty:
            df.to_csv(filename, index=False, encoding='utf-8')
            print(f"💾 Datos guardados en: {filename}")
            print(f"   Tamaño: {len(df)} filas x {len(df.columns)} columnas")
            return True
        else:
            print("❌ No hay datos para guardar")
            return False
    
    def mostrar_resumen(self, df):
        """Muestra resumen de los datos."""
        if df is None or df.empty:
            return
        
        print(f"\n{'='*70}")
        print(f"📊 RESUMEN DE DATOS".center(70))
        print(f"{'='*70}\n")
        
        print(f"Total de partidos: {len(df)}")
        print(f"Número de columnas: {len(df.columns)}")
        print(f"Período: {df['fecha'].min()} a {df['fecha'].max()}")
        print(f"\nLigas incluidas:")
        
        for liga in df['liga'].unique():
            count = len(df[df['liga'] == liga])
            print(f"  - {self.league_codes.get(liga, liga)}: {count} partidos")
        
        print(f"\n📈 ESTADÍSTICAS DE GOLES:")
        if 'goles_totales' in df.columns:
            print(f"  Promedio por partido: {df['goles_totales'].mean():.2f}")
            print(f"  Máximo: {df['goles_totales'].max()}")
            print(f"  Mínimo: {df['goles_totales'].min()}")


def menu_principal():
    """Menú interactivo del recolector."""
    collector = RealDataCollector()
    
    # Seleccionar año
    print(f"\n{'='*70}")
    print(f"RECOLECTOR DE DATOS REALES - FÚTBOL".center(70))
    print(f"{'='*70}")
    print(f"""
¿De qué temporada deseas descargar los datos?

1. Temporada 2024-25 (Aug 2024 - May 2025)
2. Temporada 2025-26 (Aug 2025 - Presente) ← RECOMENDADO (Actual)
0. Cancelar

Selecciona (0-2): """, end='')
    
    year_choice = input().strip()
    
    year_map = {
        '1': (2024, '2024-25'),
        '2': (2025, '2025-26'),
    }
    
    if year_choice not in year_map:
        print("\n¡Cancelado!")
        return
    
    season, season_name = year_map[year_choice]
    
    while True:
        print(f"\n{'='*70}")
        print(f"RECOLECTOR DE DATOS - TEMPORADA {season_name}".center(70))
        print(f"{'='*70}")
        print(f"""
1. Descargar Premier League
2. Descargar La Liga
3. Descargar Bundesliga
4. Descargar Serie A
5. Descargar Ligue 1
6. Descargar Eredivisie
7. Descargar TODAS las ligas
8. Obtener stats de un equipo
9. Cambiar temporada
0. Salir

Selecciona (0-9): """, end='')
        
        choice = input().strip()
        
        league_map = {
            '1': ('PL', f'premier_league_{season}.csv'),
            '2': ('PD', f'la_liga_{season}.csv'),
            '3': ('BL1', f'bundesliga_{season}.csv'),
            '4': ('SA', f'serie_a_{season}.csv'),
            '5': ('FL1', f'ligue_1_{season}.csv'),
            '6': ('ED', f'eredivisie_{season}.csv'),
        }
        
        if choice in league_map:
            league_code, filename = league_map[choice]
            df = collector.get_matches(league_code, season)
            
            if df is not None and not df.empty:
                collector.guardar_csv(df, filename)
                collector.mostrar_resumen(df)
        
        elif choice == '7':
            df = collector.descargar_multiples_ligas(season)
            
            if df is not None and not df.empty:
                collector.guardar_csv(df, f'todas_las_ligas_{season}.csv')
                collector.mostrar_resumen(df)
        
        elif choice == '8':
            team = input("\n📝 Nombre del equipo: ").strip()
            if team:
                collector.get_team_stats(team)
        
        elif choice == '9':
            print("\nCambiando temporada...")
            return menu_principal()
        
        elif choice == '0':
            print("\n¡Hasta luego!\n")
            break
        
        else:
            print("\n❌ Opción inválida. Intenta de nuevo.")
        
        input("\n[Presiona ENTER para continuar...]")


if __name__ == "__main__":
    try:
        menu_principal()
    except KeyboardInterrupt:
        print("\n\n¡Adiós!\n")
