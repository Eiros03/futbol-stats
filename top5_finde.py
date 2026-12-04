import io
import requests
import pandas as pd

BIG_5 = {
    "E0": "Premier League (ING)",
    "SP1": "La Liga (ESP)",
    "I1": "Serie A (ITA)",
    "D1": "Bundesliga (ALE)",
    "F1": "Ligue 1 (FRA)",
}

CUOTA_MAX = 1.40


def descargar_fixtures() -> pd.DataFrame:
    url = "https://www.football-data.co.uk/fixtures.csv"
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    df = pd.read_csv(io.BytesIO(r.content), encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    return df


def sacar_top5_finde():
    df = descargar_fixtures()

    # 1. Filtrar solo las 5 ligas
    df = df[df["Div"].isin(BIG_5.keys())].copy()
    df["Liga"] = df["Div"].map(BIG_5)

    # 2. Filtrar de Viernes (4) a Domingo (6)
    df["Fecha_dt"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    df = df[df["Fecha_dt"].dt.dayofweek.isin([4, 5, 6])].copy()

    if df.empty:
        print("No se encontraron partidos de viernes a domingo en fixtures.csv todavía.")
        return

    # Usar cuotas promedio de mercado (Avg) o Bet365 (B365) como respaldo
    def get_odd(row, col_avg, col_b365):
        val = pd.to_numeric(row.get(col_avg), errors="coerce")
        if pd.isna(val):
            val = pd.to_numeric(row.get(col_b365), errors="coerce")
        return val

    oportunidades = []

    for _, row in df.iterrows():
        h = get_odd(row, "AvgH", "B365H")
        d = get_odd(row, "AvgD", "B365D")
        a = get_odd(row, "AvgA", "B365A")
        o25 = get_odd(row, "Avg>2.5", "B365>2.5")
        u25 = get_odd(row, "Avg<2.5", "B365<2.5")

        mercados = {}
        if pd.notna(h):
            mercados["Gana Local (1)"] = h
        if pd.notna(a):
            mercados["Gana Visita (2)"] = a
        if pd.notna(o25):
            mercados["+2.5 Goles"] = o25
        if pd.notna(u25):
            mercados["-2.5 Goles"] = u25

        # Calcular Doble Oportunidad (1X y X2) a partir del 1X2
        if pd.notna(h) and pd.notna(d):
            mercados["Local o Empate (1X)"] = round(1 / ((1 / h) + (1 / d)), 2)
        if pd.notna(a) and pd.notna(d):
            mercados["Visita o Empate (X2)"] = round(1 / ((1 / a) + (1 / d)), 2)

        # Quedarse solo con mercados < 1.40 y elegir el más sólido de cada partido
        validos = {m: c for m, c in mercados.items() if 1.01 < c < CUOTA_MAX}
        if not validos:
            continue

        # Elegir el mercado con la cuota más baja (mayor probabilidad implícita)
        mejor_mercado = min(validos, key=validos.get)
        mejor_cuota = validos[mejor_mercado]
        prob_implicita = (1 / mejor_cuota) * 100

        oportunidades.append({
            "Liga": row["Liga"],
            "Fecha": row["Date"],
            "Hora": row.get("Time", ""),
            "Partido": f"{row['HomeTeam']} vs {row['AwayTeam']}",
            "Mercado (<1.40)": mejor_mercado,
            "Cuota": round(mejor_cuota, 2),
            "Prob_Implicita_%": round(prob_implicita, 1),
        })

    res = pd.DataFrame(oportunidades)
    if res.empty:
        print("Ningún partido tuvo mercados por debajo de 1.40.")
        return

    # 3. Sacar los 5 mejores partidos por cada liga (ordenados por mayor probabilidad)
    print("\n=== TOP 5 PARTIDOS POR LIGA (VIERNES A DOMINGO | CUOTAS < 1.40) ===\n")
    for liga in BIG_5.values():
        sub = (
            res[res["Liga"] == liga]
            .sort_values("Cuota", ascending=True)
            .head(5)
        )
        print(f"🏆 {liga}")
        if sub.empty:
            print("   (Sin partidos cargados aún para este fin de semana)\n")
        else:
            for _, r in sub.iterrows():
                print(
                    f"   - {r['Fecha']} {r['Hora']} | {r['Partido']} -> "
                    f"{r['Mercado (<1.40)']} @ {r['Cuota']} ({r['Prob_Implicita_%']}%)"
                )
            print()

    # Guardar en CSV por si quieres abrirlo en Excel
    res.to_csv("data/top5_finde.csv", index=False)
    print("Guardado también en data/top5_finde.csv")


if __name__ == "__main__":
    sacar_top5_finde()