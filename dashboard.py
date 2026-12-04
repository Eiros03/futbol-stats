import streamlit as st
import pandas as pd
import plotly.express as px
import ingesta
import modelo

st.set_page_config(page_title="Laboratorio de Fútbol - 10 Ligas", layout="wide")
st.title("⚽ Laboratorio Estadístico de Fútbol (10 Ligas)")

# --- Barra lateral ---
st.sidebar.header("⚙️ Controles")
if st.sidebar.button("🔄 Actualizar Data ahora", use_container_width=True):
    with st.spinner("Descargando CSVs actualizados de Football-Data..."):
        ingesta.actualizar_historico()
        ingesta.actualizar_proximos_partidos()
    st.sidebar.success("¡Datos actualizados!")
    st.rerun()

span_ewma = st.sidebar.slider(
    "Peso de partidos recientes (Span EWMA)",
    min_value=4,
    max_value=15,
    value=8,
    help="Menor valor = más peso a los últimos 3-4 partidos. Mayor valor = tendencia más estable.",
)

hist, prox = modelo.cargar_datos()

ligas_disp = sorted(hist["LigaNombre"].unique())
ligas_sel = st.sidebar.multiselect("Filtrar ligas", ligas_disp, default=ligas_disp)
hist_f = hist[hist["LigaNombre"].isin(ligas_sel)]
prox_f = prox[prox["LigaNombre"].isin(ligas_sel)]

# --- Pestañas principales ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Comparativa de Ligas",
    "🎯 Scanner de Próximos Partidos",
    "🧪 Laboratorio de Backtesting",
    "🔥 Top 5 Cuotas < 1.40",
])

# === TAB 1: MACRO ===
with tab1:
    st.subheader("Perfil estadístico de las 10 ligas")
    resumen_ligas = (
        hist_f.groupby("LigaNombre")
        .agg(
            Partidos=("TotalGoles", "count"),
            Prom_Goles=("TotalGoles", "mean"),
            Pct_Over15=("Over15", lambda x: x.mean() * 100),
            Pct_Over25=("Over25", lambda x: x.mean() * 100),
            Prom_Corners=("TotalCorners", "mean"),
            Prom_Remates=("TotalRemates", "mean"),
            Prom_Tarjetas=("TotalTarjetas", "mean"),
        )
        .reset_index()
        .sort_values("Pct_Over25", ascending=False)
    )

    st.dataframe(
        resumen_ligas.style.format({
            "Prom_Goles": "{:.2f}",
            "Pct_Over15": "{:.1f}%",
            "Pct_Over25": "{:.1f}%",
            "Prom_Corners": "{:.1f}",
            "Prom_Remates": "{:.1f}",
            "Prom_Tarjetas": "{:.2f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        fig_goles = px.bar(
            resumen_ligas,
            x="LigaNombre",
            y="Pct_Over25",
            title="% de Partidos con +2.5 Goles por Liga",
            text_auto=".1f",
        )
        st.plotly_chart(fig_goles, use_container_width=True)
    with col2:
        fig_corners = px.bar(
            resumen_ligas.sort_values("Prom_Corners", ascending=False),
            x="LigaNombre",
            y="Prom_Corners",
            title="Promedio de Córners Totales por Liga",
            text_auto=".1f",
        )
        st.plotly_chart(fig_corners, use_container_width=True)

# === TAB 2: SCANNER ===
with tab2:
    st.subheader(f"Scanner de Próximos Partidos ({len(prox_f)} encontrados)")
    if prox_f.empty:
        st.info("No hay próximos partidos cargados para las ligas seleccionadas.")
    else:
        scan = modelo.analizar_proximos_partidos(hist, prox_f, span=span_ewma)

        # Selector de línea de goles
        c1, c2, c3 = st.columns(3)
        linea_sel = c1.selectbox("Mercado de Goles", [0.5, 1.5, 2.5, 3.5], index=1, format_func=lambda x: f"+{x} Goles")
        prob_min = c2.slider("Probabilidad mínima exigida (%)", 0, 95, 70, 5)
        corners_filtro = c3.slider("Córners Esperados mínimos", 0.0, 14.0, 0.0, 0.5)

        # Calcular probabilidad y cuota justa dinámicamente para la línea elegida
        scan["Prob_Mercado"] = scan.apply(
            lambda r: modelo.prob_over_dixon_coles(r["Exp_Goles_Loc"], r["Exp_Goles_Vis"], linea_sel), axis=1
        )
        scan["Cuota_Justa"] = 1.0 / scan["Prob_Mercado"]

        scan_f = scan[
            (scan["Prob_Mercado"].fillna(0) * 100 >= prob_min)
            & (scan["Exp_Corners"].fillna(0) >= corners_filtro)
        ].sort_values("Prob_Mercado", ascending=False).copy()

        # Columnas a mostrar (si es +2.5 incluye cuota de casa y EV real)
        cols_ver = ["Date", "LigaNombre", "HomeTeam", "AwayTeam", "Exp_Total_Goles", "Prob_Mercado", "Cuota_Justa"]
        formatos = {
            "Exp_Total_Goles": "{:.2f}",
            "Prob_Mercado": "{:.1%}",
            "Cuota_Justa": "{:.2f}",
            "Exp_Corners": "{:.1f}",
            "Exp_Remates": "{:.1f}",
            "Exp_Tarjetas": "{:.1f}",
        }

        if linea_sel == 2.5:
            cols_ver += ["Cuota_Casa_O25", "EV_O25_%"]
            formatos["Cuota_Casa_O25"] = "{:.2f}"
            formatos["EV_O25_%"] = "{:+.1f}%"
        else:
            st.caption(f"💡 Si tu casa de apuestas paga **más** que la columna `Cuota_Justa` en +{linea_sel} goles, tienes ventaja matemática (EV+).")

        cols_ver += ["Exp_Corners", "Exp_Remates", "Exp_Tarjetas"]

        st.dataframe(
            scan_f[cols_ver].style.format(formatos),
            use_container_width=True,
            hide_index=True,
        )

        # --- ARMADOR DE COMBINADA (PARLAY) ---
        st.markdown("---")
        st.subheader(f"🎟️ Simulador de Combinada (+{linea_sel} Goles)")
        if not scan_f.empty:
            scan_f["Etiqueta"] = (
                scan_f["HomeTeam"] + " vs " + scan_f["AwayTeam"]
                + " (" + (scan_f["Prob_Mercado"] * 100).round(1).astype(str) + "%)"
            )
            elegidos = st.multiselect(
                "Selecciona los partidos que quieres juntar en una combinada:",
                options=scan_f["Etiqueta"].tolist(),
            )
            if elegidos:
                sub_comb = scan_f[scan_f["Etiqueta"].isin(elegidos)]
                prob_total = sub_comb["Prob_Mercado"].prod()
                cuota_justa_total = 1.0 / prob_total

                m1, m2, m3 = st.columns(3)
                m1.metric("Partidos combinados", len(sub_comb))
                m2.metric("Probabilidad real de acertar TODOS", f"{prob_total*100:.1f}%")
                m3.metric("Cuota mínima justa a exigir", f"{cuota_justa_total:.2f}")
                st.caption("Si la cuota multiplicada en tu casa de apuestas es mayor a la 'Cuota mínima justa', tu combinada tiene EV+.")

        st.markdown("---")
        st.subheader("🤖 Exportar selección para Gemini (0 tokens de API)")
        resumen_txt = modelo.generar_resumen_gemini(scan_f.head(8))
        st.code(resumen_txt, language="markdown")

# === TAB 3: BACKTESTING ===
with tab3:
    st.subheader("Simulador Histórico de Estrategia (Sin sesgo de futuro)")
    b1, b2, b3, b4, b5 = st.columns(5)
    mercado_bt = b1.selectbox("Mercado", ["Over 2.5", "Under 2.5"])
    ev_bt = b2.number_input("EV+ Mínimo (%)", value=5.0, step=1.0)
    cmin_bt = b3.number_input("Cuota Mínima", value=1.60, step=0.05)
    cmax_bt = b4.number_input("Cuota Máxima", value=2.40, step=0.05)
    stake_bt = b5.number_input("Stake fijo (S/)", value=10.0, step=5.0)

    apuestas = modelo.ejecutar_backtest(
        hist_f,
        mercado=mercado_bt,
        span=span_ewma,
        ev_minimo=ev_bt,
        cuota_min=cmin_bt,
        cuota_max=cmax_bt,
        stake=stake_bt,
    )

    if apuestas.empty:
        st.warning("Ningún partido histórico cumplió estos filtros. Prueba bajar el EV+ mínimo.")
    else:
        n_apuestas = len(apuestas)
        aciertos = apuestas["Gano"].mean() * 100
        ganancia_neta = apuestas["Ganancia"].sum()
        roi = (ganancia_neta / (n_apuestas * stake_bt)) * 100

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Apuestas Simuladas", f"{n_apuestas}")
        m2.metric("Tasa de Acierto", f"{aciertos:.1f}%")
        m3.metric("Ganancia Neta", f"S/ {ganancia_neta:+.2f}")
        m4.metric("ROI", f"{roi:+.2f}%")

        fig_bt = px.line(
            apuestas,
            x="Date",
            y="Balance_Acum",
            title=f"Curva de Balance Acumulado ({mercado_bt} | EV >= {ev_bt}%)",
            labels={"Balance_Acum": "Balance (S/)", "Date": "Fecha"},
        )
        fig_bt.add_hline(y=0, line_dash="dash", line_color="red")
        st.plotly_chart(fig_bt, use_container_width=True)


# === TAB 4: TOP 5 CUOTAS BAJAS ===
with tab4:
    st.subheader("🔥 Top 5 Partidos por Liga (Mercados < Cuota Máxima)")
    c1, c2 = st.columns(2)
    cuota_max = c1.number_input("Cuota máxima", min_value=1.05, max_value=2.00, value=1.40, step=0.05)
    solo_finde = c2.checkbox("Filtrar solo Viernes a Domingo", value=False)

    df_t4 = prox_f.copy()
    if not df_t4.empty:
        df_t4["Fecha_dt"] = pd.to_datetime(df_t4["Date"], dayfirst=True, format="mixed")
        if solo_finde:
            df_t4 = df_t4[df_t4["Fecha_dt"].dt.day_of_week.isin([4, 5, 6])]

    if df_t4.empty:
        st.info("No hay partidos disponibles con ese filtro de fechas todavía.")
    else:
        def get_odd(row, col_avg, col_b365):
            val = pd.to_numeric(row.get(col_avg), errors="coerce")
            return val if pd.notna(val) else pd.to_numeric(row.get(col_b365), errors="coerce")

        filas = []
        for _, row in df_t4.iterrows():
            h = get_odd(row, "AvgH", "B365H")
            d = get_odd(row, "AvgD", "B365D")
            a = get_odd(row, "AvgA", "B365A")
            o25 = get_odd(row, "Avg>2.5", "B365>2.5")
            u25 = get_odd(row, "Avg<2.5", "B365<2.5")

            mercados = {}
            if pd.notna(h): mercados["Gana Local (1)"] = h
            if pd.notna(a): mercados["Gana Visita (2)"] = a
            if pd.notna(o25): mercados["+2.5 Goles"] = o25
            if pd.notna(u25): mercados["-2.5 Goles"] = u25
            if pd.notna(h) and pd.notna(d): mercados["Local o Empate (1X)"] = round(1 / ((1 / h) + (1 / d)), 2)
            if pd.notna(a) and pd.notna(d): mercados["Visita o Empate (X2)"] = round(1 / ((1 / a) + (1 / d)), 2)

            validos = {m: c for m, c in mercados.items() if 1.01 < c < cuota_max}
            if not validos:
                continue

            mejor_m = min(validos, key=validos.get)
            mejor_c = validos[mejor_m]
            filas.append({
                "Liga": row["LigaNombre"],
                "Fecha": row["Date"],
                "Hora": row.get("Time", ""),
                "Partido": f"{row['HomeTeam']} vs {row['AwayTeam']}",
                "Mercado": mejor_m,
                "Cuota": round(mejor_c, 2),
                "Prob_Implicita": (1 / mejor_c),
            })

        if not filas:
            st.warning(f"Ningún partido tiene mercados por debajo de {cuota_max}.")
        else:
            res_t4 = pd.DataFrame(filas)
            top5 = (
                res_t4.sort_values(["Liga", "Cuota"])
                .groupby("Liga", as_index=False)
                .head(5)
            )
            st.dataframe(
                top5.style.format({"Cuota": "{:.2f}", "Prob_Implicita": "{:.1%}"}),
                use_container_width=True,
                hide_index=True,
            )