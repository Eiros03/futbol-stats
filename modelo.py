import numpy as np
import pandas as pd
from scipy.stats import poisson


def cargar_datos():
    hist = pd.read_csv("data/historico_10_ligas.csv", parse_dates=["Date"])
    prox = pd.read_csv("data/proximos_partidos.csv")
    return hist, prox


def prob_over_poisson(lam: float, linea: float) -> float:
    """Mantenida por compatibilidad: Poisson 1D simple."""
    if pd.isna(lam) or lam <= 0:
        return np.nan
    k = int(np.floor(linea))
    return float(1.0 - poisson.cdf(k, lam))


def matriz_dixon_coles(lam_h: float, lam_a: float, rho: float = -0.10, max_goles: int = 8) -> np.ndarray | None:
    """
    Construye la matriz de probabilidades de marcadores (0..max_goles)
    aplicando la corrección de Dixon-Coles para marcadores bajos (0-0, 1-0, 0-1, 1-1).
    """
    if pd.isna(lam_h) or pd.isna(lam_a) or lam_h <= 0 or lam_a <= 0:
        return None

    goles = np.arange(0, max_goles + 1)
    p_h = poisson.pmf(goles, lam_h)
    p_a = poisson.pmf(goles, lam_a)
    matriz = np.outer(p_h, p_a)

    # Factores de corrección tau de Dixon-Coles (acotados para evitar probabilidades negativas)
    tau_00 = max(0.0, 1.0 - (lam_h * lam_a * rho))
    tau_10 = max(0.0, 1.0 + (lam_a * rho))
    tau_01 = max(0.0, 1.0 + (lam_h * rho))
    tau_11 = max(0.0, 1.0 - rho)

    matriz[0, 0] *= tau_00
    matriz[1, 0] *= tau_10
    matriz[0, 1] *= tau_01
    matriz[1, 1] *= tau_11

    # Renormalizar para que la suma sea exactamente 1.0
    total = matriz.sum()
    return matriz / total if total > 0 else matriz


def prob_over_dixon_coles(lam_h: float, lam_a: float, linea: float, rho: float = -0.10) -> float:
    """Calcula P(Goles Totales > linea) usando la matriz ajustada de Dixon-Coles."""
    matriz = matriz_dixon_coles(lam_h, lam_a, rho=rho)
    if matriz is None:
        return np.nan

    k = int(np.floor(linea))
    idx_h, idx_a = np.indices(matriz.shape)
    prob_over = matriz[(idx_h + idx_a) > k].sum()
    return float(prob_over)


def calcular_ewma_ajustado(hist: pd.DataFrame, span: int = 8) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Calcula fuerzas relativas de ataque y defensa ajustadas por la calidad del rival
    y promedios EWMA para volumen (córners, remates, tarjetas).
    """
    df = hist.sort_values("Date").copy()

    # 1. Promedios base por liga (Local y Visita)
    medias_liga = (
        df.groupby("Div")
        .agg(media_hg=("FTHG", "mean"), media_ag=("FTAG", "mean"))
        .reset_index()
    )
    df = df.merge(medias_liga, on="Div", how="left")

    # 2. Fortaleza defensiva/ofensiva promedio de cada rival para ajustar cada partido
    def_vis_rival = df.groupby("AwayTeam")["FTHG"].transform("mean") / df["media_hg"]
    def_loc_rival = df.groupby("HomeTeam")["FTAG"].transform("mean") / df["media_ag"]
    atk_vis_rival = df.groupby("AwayTeam")["FTAG"].transform("mean") / df["media_ag"]
    atk_loc_rival = df.groupby("HomeTeam")["FTHG"].transform("mean") / df["media_hg"]

    # Goles ajustados por calidad del rival (acotando extremos para estabilidad)
    df["atk_loc_adj"] = (df["FTHG"] / df["media_hg"]) / def_vis_rival.clip(0.5, 2.0)
    df["def_loc_adj"] = (df["FTAG"] / df["media_ag"]) / atk_vis_rival.clip(0.5, 2.0)
    df["atk_vis_adj"] = (df["FTAG"] / df["media_ag"]) / def_loc_rival.clip(0.5, 2.0)
    df["def_vis_adj"] = (df["FTHG"] / df["media_hg"]) / atk_loc_rival.clip(0.5, 2.0)

    # 3. EWMA por equipo (Local)
    loc_stats = []
    for team, grp in df.groupby("HomeTeam"):
        row = {
            "HomeTeam": team,
            "PJ_Loc": len(grp),
            "atk_rel_loc": grp["atk_loc_adj"].ewm(span=span, adjust=False).mean().iloc[-1],
            "def_rel_loc": grp["def_loc_adj"].ewm(span=span, adjust=False).mean().iloc[-1],
        }
        for orig, nuevo in [
            ("HC", "corners_favor_loc"), ("AC", "corners_contra_loc"),
            ("HS", "remates_favor_loc"), ("AS", "remates_contra_loc"),
            ("HY", "tarjetas_loc"),
        ]:
            if orig in grp.columns:
                row[nuevo] = grp[orig].ewm(span=span, adjust=False).mean().iloc[-1]
        loc_stats.append(row)

    # 4. EWMA por equipo (Visita)
    vis_stats = []
    for team, grp in df.groupby("AwayTeam"):
        row = {
            "AwayTeam": team,
            "PJ_Vis": len(grp),
            "atk_rel_vis": grp["atk_vis_adj"].ewm(span=span, adjust=False).mean().iloc[-1],
            "def_rel_vis": grp["def_vis_adj"].ewm(span=span, adjust=False).mean().iloc[-1],
        }
        for orig, nuevo in [
            ("AC", "corners_favor_vis"), ("HC", "corners_contra_vis"),
            ("AS", "remates_favor_vis"), ("HS", "remates_contra_vis"),
            ("AY", "tarjetas_vis"),
        ]:
            if orig in grp.columns:
                row[nuevo] = grp[orig].ewm(span=span, adjust=False).mean().iloc[-1]
        vis_stats.append(row)

    return pd.DataFrame(loc_stats), pd.DataFrame(vis_stats), medias_liga


def analizar_proximos_partidos(hist: pd.DataFrame, prox: pd.DataFrame, span: int = 8) -> pd.DataFrame:
    df_loc, df_vis, medias_liga = calcular_ewma_ajustado(hist, span=span)

    res = (
        prox.merge(df_loc, on="HomeTeam", how="left")
        .merge(df_vis, on="AwayTeam", how="left")
        .merge(medias_liga, on="Div", how="left")
    )

    # Modelo multiplicativo: Ataque_Rel * Defensa_Rel * Media_Liga
    res["Exp_Goles_Loc"] = res["atk_rel_loc"] * res["def_rel_vis"] * res["media_hg"]
    res["Exp_Goles_Vis"] = res["atk_rel_vis"] * res["def_rel_loc"] * res["media_ag"]
    res["Exp_Total_Goles"] = res["Exp_Goles_Loc"] + res["Exp_Goles_Vis"]

    # Proyecciones de volumen
    res["Exp_Corners"] = (
        (res["corners_favor_loc"] + res["corners_contra_vis"]) / 2
        + (res["corners_favor_vis"] + res["corners_contra_loc"]) / 2
    )
    res["Exp_Remates"] = (
        (res["remates_favor_loc"] + res["remates_contra_vis"]) / 2
        + (res["remates_favor_vis"] + res["remates_contra_loc"]) / 2
    )
    res["Exp_Tarjetas"] = res["tarjetas_loc"] + res["tarjetas_vis"]

    # Probabilidades con Dixon-Coles
    res["Prob_O15"] = res.apply(lambda r: prob_over_dixon_coles(r["Exp_Goles_Loc"], r["Exp_Goles_Vis"], 1.5), axis=1)
    res["Prob_O25"] = res.apply(lambda r: prob_over_dixon_coles(r["Exp_Goles_Loc"], r["Exp_Goles_Vis"], 2.5), axis=1)
    res["Prob_U25"] = 1.0 - res["Prob_O25"]

    res["Cuota_Justa_O15"] = 1.0 / res["Prob_O15"]
    res["Cuota_Justa_O25"] = 1.0 / res["Prob_O25"]
    res["Cuota_Justa_U25"] = 1.0 / res["Prob_U25"]

    col_o25 = "Avg>2.5" if "Avg>2.5" in res.columns else "B365>2.5"
    col_u25 = "Avg<2.5" if "Avg<2.5" in res.columns else "B365<2.5"

    res["Cuota_Casa_O25"] = pd.to_numeric(res.get(col_o25, np.nan), errors="coerce")
    res["Cuota_Casa_U25"] = pd.to_numeric(res.get(col_u25, np.nan), errors="coerce")

    res["EV_O25_%"] = ((res["Prob_O25"] * res["Cuota_Casa_O25"]) - 1.0) * 100
    res["EV_U25_%"] = ((res["Prob_U25"] * res["Cuota_Casa_U25"]) - 1.0) * 100

    return res


def ejecutar_backtest(
    hist: pd.DataFrame,
    mercado: str = "Over 2.5",
    span: int = 8,
    ev_minimo: float = 5.0,
    cuota_min: float = 1.50,
    cuota_max: float = 2.50,
    stake: float = 10.0,
) -> pd.DataFrame:
    """
    Backtesting sin sesgo de futuro usando el modelo multiplicativo + Dixon-Coles.
    """
    df = hist.sort_values("Date").copy()

    # Media histórica expansiva por liga (sin mirar el futuro)
    df["media_hg"] = df.groupby("Div")["FTHG"].transform(lambda s: s.expanding().mean().shift(1))
    df["media_ag"] = df.groupby("Div")["FTAG"].transform(lambda s: s.expanding().mean().shift(1))

    # Fuerzas relativas desplazadas 1 partido hacia atrás (shift(1))
    df["atk_loc"] = (df["FTHG"] / df["media_hg"]).groupby(df["HomeTeam"]).transform(
        lambda s: s.ewm(span=span, adjust=False).mean().shift(1)
    )
    df["def_loc"] = (df["FTAG"] / df["media_ag"]).groupby(df["HomeTeam"]).transform(
        lambda s: s.ewm(span=span, adjust=False).mean().shift(1)
    )
    df["atk_vis"] = (df["FTAG"] / df["media_ag"]).groupby(df["AwayTeam"]).transform(
        lambda s: s.ewm(span=span, adjust=False).mean().shift(1)
    )
    df["def_vis"] = (df["FTHG"] / df["media_hg"]).groupby(df["AwayTeam"]).transform(
        lambda s: s.ewm(span=span, adjust=False).mean().shift(1)
    )

    df["n_loc"] = df.groupby("HomeTeam").cumcount()
    df["n_vis"] = df.groupby("AwayTeam").cumcount()
    df = df[(df["n_loc"] >= 5) & (df["n_vis"] >= 5)].copy()

    df["Exp_Loc"] = df["atk_loc"] * df["def_vis"] * df["media_hg"]
    df["Exp_Vis"] = df["atk_vis"] * df["def_loc"] * df["media_ag"]

    if mercado == "Over 2.5":
        df["Prob"] = df.apply(lambda r: prob_over_dixon_coles(r["Exp_Loc"], r["Exp_Vis"], 2.5), axis=1)
        col_cuota = "Avg>2.5" if "Avg>2.5" in df.columns else "B365>2.5"
        df["Gano"] = df["Over25"] == 1
    else:
        df["Prob"] = 1.0 - df.apply(lambda r: prob_over_dixon_coles(r["Exp_Loc"], r["Exp_Vis"], 2.5), axis=1)
        col_cuota = "Avg<2.5" if "Avg<2.5" in df.columns else "B365<2.5"
        df["Gano"] = df["Over25"] == 0

    df["Cuota"] = pd.to_numeric(df[col_cuota], errors="coerce")
    df["EV_%"] = ((df["Prob"] * df["Cuota"]) - 1.0) * 100

    apuestas = df[
        (df["EV_%"] >= ev_minimo)
        & (df["Cuota"] >= cuota_min)
        & (df["Cuota"] <= cuota_max)
        & (df["Cuota"].notna())
    ].copy()

    if apuestas.empty:
        return apuestas

    apuestas["Ganancia"] = np.where(apuestas["Gano"], stake * (apuestas["Cuota"] - 1.0), -stake)
    apuestas["Balance_Acum"] = apuestas["Ganancia"].cumsum()
    return apuestas


def generar_resumen_gemini(df_filtrado: pd.DataFrame) -> str:
    if df_filtrado.empty:
        return "No hay partidos que cumplan los filtros actuales."

    lineas = [
        "Analiza estos partidos filtrados por mi modelo estadístico (EWMA Ajustado + Dixon-Coles).",
        "Busca contexto real: bajas clave, rotaciones, árbitro, clima o motivación en tabla:\n",
    ]
    for _, r in df_filtrado.iterrows():
        lineas.append(
            f"- **{r['LigaNombre']}** | {r['Date']} | **{r['HomeTeam']} vs {r['AwayTeam']}**\n"
            f"  Goles Esp: {r['Exp_Total_Goles']:.2f} ({r['Exp_Goles_Loc']:.2f} vs {r['Exp_Goles_Vis']:.2f}) | "
            f"Prob +1.5: {r['Prob_O15']*100:.1f}% | Prob +2.5: {r['Prob_O25']*100:.1f}% "
            f"(Cuota casa: {r['Cuota_Casa_O25']:.2f}, EV: {r['EV_O25_%']:+.1f}%) | "
            f"Córners Esp: {r['Exp_Corners']:.1f} | Remates Esp: {r['Exp_Remates']:.1f} | Tarjetas Esp: {r['Exp_Tarjetas']:.1f}"
        )
    return "\n".join(lineas)