import os
import io
import requests
import pandas as pd

# Las 10 ligas del "punto dulce"
LIGAS = {
    # 5 Grandes Europeas
    "E0": "Premier League (ING)",
    "SP1": "La Liga (ESP)",
    "I1": "Serie A (ITA)",
    "D1": "Bundesliga (ALE)",
    "F1": "Ligue 1 (FRA)",
    # 10 Ligas del "punto dulce"
    "E1": "Championship (ING)",
    "E2": "League One (ING)",
    "D2": "2. Bundesliga (ALE)",
    "N1": "Eredivisie (NED)",
    "B1": "Jupiler Pro (BEL)",
    "SP2": "Segunda Div (ESP)",
    "I2": "Serie B (ITA)",
    "F2": "Ligue 2 (FRA)",
    "P1": "Primeira Liga (POR)",
    "SC0": "Premiership (ESC)",
}

TEMPORADAS = ["2526", "2627"]  # Pasada (backtest) y actual

COLUMNAS_BASE = [
    "Div", "Date", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG",        # Goles
    "HS", "AS",            # Remates totales
    "HST", "AST",          # Remates al arco
    "HC", "AC",            # Córners
    "HF", "AF",            # Faltas
    "HY", "AY", "HR", "AR" # Tarjetas amarillas y rojas
]

COLUMNAS_CUOTAS = [
    "AvgH", "AvgD", "AvgA", "B365H", "B365D", "B365A", "B365>2.5", "B365<2.5", "Avg>2.5", "Avg<2.5", "Max>2.5", "Max<2.5",
]

os.makedirs("data", exist_ok=True)


def descargar_csv(url: str) -> pd.DataFrame | None:
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        df = pd.read_csv(io.BytesIO(r.content), encoding="utf-8-sig")
        df.columns = df.columns.str.strip()
        return df
    except UnicodeDecodeError:
        df = pd.read_csv(io.BytesIO(r.content), encoding="latin1")
        df.columns = df.columns.str.replace("ï»¿", "", regex=False).str.strip()
        return df
    except Exception as e:
        print(f"Error descargando {url}: {e}")
        return None


def actualizar_historico():
    frames = []
    for temp in TEMPORADAS:
        for codigo, nombre in LIGAS.items():
            url = f"https://www.football-data.co.uk/mmz4281/{temp}/{codigo}.csv"
            df = descargar_csv(url)
            if df is None or df.empty:
                continue

            # Asegurar que existan todas las columnas deseadas
            cols_disponibles = [c for c in COLUMNAS_BASE + COLUMNAS_CUOTAS if c in df.columns]
            df = df[cols_disponibles].copy()
            df["Temporada"] = temp
            df["LigaNombre"] = nombre
            frames.append(df)

    historico = pd.concat(frames, ignore_index=True)

    # Limpieza de fechas y filas vacías
    historico = historico.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    historico["Date"] = pd.to_datetime(historico["Date"], dayfirst=True, format="mixed")
    historico = historico.sort_values("Date").reset_index(drop=True)

    # Métricas derivadas rápidas para el dashboard
    historico["TotalGoles"] = historico["FTHG"] + historico["FTAG"]
    historico["TotalCorners"] = historico["HC"] + historico["AC"]
    historico["TotalRemates"] = historico["HS"] + historico["AS"]
    historico["TotalTarjetas"] = (
        historico["HY"] + historico["AY"] + historico["HR"] + historico["AR"]
    )
    historico["Over15"] = (historico["TotalGoles"] > 1.5).astype(int)
    historico["Over25"] = (historico["TotalGoles"] > 2.5).astype(int)

    historico.to_csv("data/historico_10_ligas.csv", index=False)
    print(f"Histórico actualizado: {len(historico)} partidos guardados.")


def actualizar_proximos_partidos():
    url = "https://www.football-data.co.uk/fixtures.csv"
    df = descargar_csv(url)
    if df is None:
        return

    df = df[df["Div"].isin(LIGAS.keys())].copy()
    df["LigaNombre"] = df["Div"].map(LIGAS)

    # Filtrar solo partidos que aún no han empezado (hora UK)
    ahora_uk = pd.Timestamp.now(tz="Europe/London").tz_localize(None)
    hora_str = df["Time"].fillna("23:59").astype(str) if "Time" in df.columns else "23:59"
    fecha_hora = pd.to_datetime(
        df["Date"].astype(str) + " " + hora_str,
        dayfirst=True,
        format="mixed",
        errors="coerce",
    )
    df = df[fecha_hora > ahora_uk].copy()

    cols = [c for c in ["Div", "LigaNombre", "Date", "Time", "HomeTeam", "AwayTeam"] + COLUMNAS_CUOTAS if c in df.columns]
    df = df[cols]
    df.to_csv("data/proximos_partidos.csv", index=False)
    print(f"Próximos partidos guardados: {len(df)} encuentros futuros en tus ligas.")


if __name__ == "__main__":
    actualizar_historico()
    actualizar_proximos_partidos()