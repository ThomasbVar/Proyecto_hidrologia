# analisis_esc.py
# Funciones del notebook 3 (escenarios) que no estaban en funciones.py: representatividad de la celda, comparación del forzante,
# firmas hidrológicas y cambios. No modifica config.py ni funciones.py: los usa.
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import Rectangle
from scipy import stats
import config as C
import funciones as fn

# Fuentes que se comparan en las firmas (en este orden)
ETQ = {'observado': 'observado', 'sim_dias_obs': 'simulado (días con dato)', 'hist': 'simulado histórico',
       'ssp245': 'SSP245', 'ssp585': 'SSP585'}
COL = {'observado': '#000000', 'sim_dias_obs': '#E69F00', 'hist': '#7F7F7F', 'ssp245': '#2E75B6', 'ssp585': '#C0392B'}
NOM = {'pcp': 'Lluvia', 'tmax': 'Tmax', 'tmin': 'Tmin', 'solar': 'Radiación solar', 'humedad': 'Humedad relativa', 'viento': 'Viento'}
UNI = {'pcp': 'mm/año', 'tmax': '°C', 'tmin': '°C', 'solar': 'MJ/m²/día', 'humedad': 'fracción', 'viento': 'm/s'}
UNI_DIA = {'pcp': 'mm/día', 'tmax': '°C', 'tmin': '°C', 'solar': 'MJ/m²/día', 'humedad': 'fracción', 'viento': 'm/s'}


def _cols(d):
    """Serie -> [Serie]; DataFrame -> lista de sus columnas."""
    return [d] if isinstance(d, pd.Series) else [d[c] for c in d.columns]


def _color(k):
    return COL.get(k, fn.COLOR_ESC.get(k))


# =====================================================================================================
# A. Representatividad de la celda del clima proyectado
# =====================================================================================================
def representatividad_celdas(polys, ruta_png, ruta_csv, tam_celda_km=10, tamanos_km=(1, 5, 10, 25, 50), res_m=250):
    """Cuántas celdas cuadradas de distintos tamaños caben en la cuenca y mapa de la celda elegida.
    polys: lista (una por subcuenca) de listas de anillos Nx2 en metros (fn.leer_shp_poligonos). Muestrea una malla de res_m dentro de los
    polígonos. Devuelve la tabla (una fila por tamaño de celda) y la guarda en ruta_csv; el mapa va a ruta_png."""
    todos = np.vstack([r for p in polys for r in p])
    x0, y0, x1, y1 = todos[:, 0].min(), todos[:, 1].min(), todos[:, 0].max(), todos[:, 1].max()
    gx, gy = np.meshgrid(np.arange(x0, x1, res_m) + res_m / 2, np.arange(y0, y1, res_m) + res_m / 2)
    pts = np.c_[gx.ravel(), gy.ravel()]
    sub_de_punto = np.full(len(pts), -1)
    for k, p in enumerate(polys):
        dentro = np.zeros(len(pts), bool)
        for r in p:
            dentro |= Path(r).contains_points(pts)
        sub_de_punto[dentro] = k
    en = sub_de_punto >= 0
    px, py, ps = pts[en, 0], pts[en, 1], sub_de_punto[en]
    area_cuenca = en.sum() * (res_m / 1000) ** 2
    cent = np.array([np.vstack(p).mean(axis=0) for p in polys])

    def contar(tam_km, ox=0.0, oy=0.0):
        t = tam_km * 1000
        ij = np.floor(np.c_[px - ox, py - oy] / t).astype(int)
        u, n = np.unique(ij, axis=0, return_counts=True)
        return {(a, b): c * res_m ** 2 / t ** 2 for (a, b), c in zip(u, n)}

    filas = []
    for s in tamanos_km:
        t = s * 1000
        toca, mayor = [], []
        for ox in (0, t / 3, 2 * t / 3):
            for oy in (0, t / 3, 2 * t / 3):
                fr = contar(s, ox, oy)
                toca.append(len(fr)); mayor.append(sum(v >= 0.5 for v in fr.values()))
        filas.append({'celda_km': s, 'area_celda_km2': s * s, 'celdas_que_tocan_la_cuenca': int(np.median(toca)),
                      'rango_segun_posicion': f'{min(toca)}-{max(toca)}', 'celdas_mas_de_la_mitad_dentro': int(np.median(mayor)),
                      'cuenca_/_celda': round(area_cuenca / (s * s), 1), 'subcuencas_por_celda': round(len(polys) / np.median(toca), 1)})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(ruta_csv, index=False)
    print(f'Área de la cuenca (muestreo a {res_m} m): {area_cuenca:,.0f} km² en {len(polys)} subcuencas.')
    print(tabla.to_string(index=False))

    fr = contar(tam_celda_km)
    t = tam_celda_km * 1000
    n_cent = {}
    for a, b in map(tuple, np.floor(cent / t).astype(int)):
        n_cent[(a, b)] = n_cent.get((a, b), 0) + 1
    sub_en_celda = [len(np.unique(np.floor(np.c_[px[ps == k], py[ps == k]] / t).astype(int), axis=0)) for k in range(len(polys))]

    fig, ax = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={'width_ratios': [1.5, 1]})
    a0 = ax[0]
    cmap = plt.cm.YlGnBu
    for (a, b), f in fr.items():
        a0.add_patch(Rectangle((a * t / 1000, b * t / 1000), tam_celda_km, tam_celda_km, facecolor=cmap(f), edgecolor='0.35', lw=0.8, alpha=0.85))
        if f >= 0.05:
            a0.text((a + 0.5) * tam_celda_km, (b + 0.5) * tam_celda_km, f'{100 * f:.0f}%', ha='center', va='center', fontsize=8,
                    color='w' if f > 0.6 else 'k')
    for p in polys:
        for r in p:
            a0.plot(r[:, 0] / 1000, r[:, 1] / 1000, color='k', lw=0.6)
    a0.plot(cent[:, 0] / 1000, cent[:, 1] / 1000, 'o', ms=2.5, color='crimson', label='centroide de cada subcuenca')
    a0.set_aspect('equal'); a0.set_xlabel('Este (km, EPSG:9377)'); a0.set_ylabel('Norte (km)')
    a0.set_title(f'Celdas de {tam_celda_km} km: {len(fr)} tocan la cuenca,\n{sum(v >= 0.5 for v in fr.values())} con más de la mitad dentro '
                 f'(cuadrícula anclada en 0)', fontsize=10)
    a0.legend(loc='lower right', fontsize=8, frameon=False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    fig.colorbar(sm, ax=a0, shrink=0.6, label='fracción de la celda dentro de la cuenca')
    ex = np.array(list(fr.keys())) * tam_celda_km
    a0.set_xlim(ex[:, 0].min() - 1, ex[:, 0].max() + tam_celda_km + 1); a0.set_ylim(ex[:, 1].min() - 1, ex[:, 1].max() + tam_celda_km + 1)
    a1 = ax[1]
    xx = np.arange(len(tabla)); w = 0.38
    a1.bar(xx - w / 2, tabla['celdas_que_tocan_la_cuenca'], w, label='celdas que tocan la cuenca', color='tab:blue')
    a1.bar(xx + w / 2, tabla['celdas_mas_de_la_mitad_dentro'], w, label='con más de la mitad dentro', color='tab:orange')
    a1.axhline(len(polys), color='crimson', ls='--', lw=1)
    a1.text(len(xx) - 0.5, len(polys), f'{len(polys)} subcuencas', color='crimson', ha='right', va='bottom', fontsize=8)
    for i, v in enumerate(tabla['celdas_que_tocan_la_cuenca']):
        a1.text(i - w / 2, v, str(v), ha='center', va='bottom', fontsize=8)
    a1.set_yscale('log'); a1.set_xticks(xx); a1.set_xticklabels([f'{s} km' for s in tabla['celda_km']])
    a1.set_xlabel('tamaño de la celda'); a1.set_ylabel('número de celdas (escala log)'); a1.legend(fontsize=8, frameon=False)
    a1.set_title('Cuántas celdas caben en la cuenca según su tamaño\n(mediana sobre 9 posiciones de la cuadrícula)', fontsize=10)
    fig.tight_layout(); fig.savefig(ruta_png, dpi=150); plt.show()

    print(f'Con celdas de {tam_celda_km} km: {sum(v == 1 for v in sub_en_celda)} de {len(polys)} subcuencas caen enteras en una sola celda; '
          f'una subcuenca toca en promedio {np.mean(sub_en_celda):.1f} celdas; las celdas contienen entre {min(n_cent.values())} y '
          f'{max(n_cent.values())} centroides de subcuenca.')
    print('La cuadrícula es cuadrada en metros (EPSG:9377) y está anclada en 0; la grilla real del producto está en grados y su posición '
          'exacta cambia el conteo (ver rango_segun_posicion).')
    return tabla


# =====================================================================================================
# B. Forzante: clima observado del modelo contra clima proyectado
# =====================================================================================================
def clima_observado(zip_cal, zip_val, periodo):
    """Clima que usa el modelo con datos observados: junta el del modelo de calibración y el de validación y recorta a `periodo` (años)."""
    o = fn.leer_clima_modelo(zip_cal)
    try:
        v = fn.leer_clima_modelo(zip_val)
        o = {k: o[k].combine_first(v[k]) for k in o}
    except Exception as e:
        print('No se pudo leer el clima del modelo de validación:', e)
    return {k: fn.recortar_anios(x, *periodo) for k, x in o.items()}


def serie_cuenca(df, v, areas):
    """Serie diaria de la cuenca: promedio simple de los pluviómetros (lluvia) o promedio ponderado por el área de las subcuencas."""
    if v == 'pcp':
        return df.mean(axis=1)
    w = np.array([areas[i + 1] for i in range(df.shape[1])], float)
    ok = df.notna().values
    return pd.Series((df.fillna(0).values * w).sum(axis=1) / (ok * w).sum(axis=1), index=df.index)


def series_cuenca(clima, areas):
    return {v: serie_cuenca(clima[v], v, areas) for v in fn.VARIABLES_CLIMA}


def _anual(s, v):
    return s.groupby(s.index.year).sum() if v == 'pcp' else s.groupby(s.index.year).mean()


def _mensual(s, v):
    m = s.resample('MS').sum() if v == 'pcp' else s.resample('MS').mean()
    return m.groupby(m.index.month).mean()


def tabla_forzante(series, escenarios):
    """Media anual de la cuenca, observada y de cada escenario, con el cambio en unidades, en % y en desviaciones estándar entre años
    del observado. series = {'obs': {variable: Serie diaria}, '<escenario>': {...}}."""
    filas = []
    def fila_de(nombre, uni, ao, ap_por_esc):
        fila = {'variable': nombre, 'unidad': uni, 'observado': ao.mean(), 'desv_entre_anios': ao.std()}
        for e, ap in ap_por_esc.items():
            d = ap.mean() - ao.mean()
            fila.update({e: ap.mean(), f'{e}_cambio': d, f'{e}_cambio_%': 100 * d / ao.mean(), f'{e}_cambio_en_desv': d / ao.std()})
        return fila
    for v in fn.VARIABLES_CLIMA:
        filas.append(fila_de(NOM[v], UNI[v], _anual(series['obs'][v], v), {e: _anual(series[e][v], v) for e in escenarios}))
    rango = lambda k: (series[k]['tmax'] - series[k]['tmin']).groupby(series[k]['tmax'].index.year).mean()
    filas.append(fila_de('Rango diurno (Tmax-Tmin)', '°C', rango('obs'), {e: rango(e) for e in escenarios}))
    return pd.DataFrame(filas)


def avisos_forzante(tabla, escenarios, umbral_desv=3.0):
    """Imprime un aviso por cada variable cuyo cambio supera `umbral_desv` desviaciones entre años, o cuyo valor proyectado es menos de la
    mitad o más del doble del observado (señal de unidades distintas o de sesgo del producto)."""
    hubo = False
    for _, f in tabla.iterrows():
        for e in escenarios:
            razon = f[e] / f['observado'] if f['observado'] != 0 else np.nan
            if abs(f[f'{e}_cambio_en_desv']) > umbral_desv or razon < 0.5 or razon > 2:
                print(f'Aviso {e}, {f["variable"]}: observado {f["observado"]:.3g}, proyectado {f[e]:.3g} {f["unidad"]} '
                      f'({f[f"{e}_cambio_en_desv"]:+.1f} desviaciones entre años). Revisar unidades y sesgo del producto.')
                hubo = True
    if not hubo:
        print('Ninguna variable cambia más de 3 desviaciones entre años ni queda a menos de la mitad o más del doble del observado.')


def graficar_forzante_ciclo(series, escenarios, periodos, ruta):
    """Ciclo mensual de las seis variables: observado y cada escenario."""
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.5)); axs = axs.ravel()
    meses = np.arange(1, 13)
    for ax, v in zip(axs, fn.VARIABLES_CLIMA):
        for k in ['obs'] + list(escenarios):
            ax.plot(meses, _mensual(series[k][v], v).reindex(meses), color='k' if k == 'obs' else _color(k), marker='o', ms=3,
                    label='observado' if k == 'obs' else k.upper())
        ax.set_title(f'{NOM[v]} ({"mm/mes" if v == "pcp" else UNI[v]})', fontsize=10); ax.set_xticks(meses)
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle(f'Ciclo mensual de la cuenca: observado {periodos["obs"][0]}-{periodos["obs"][1]} y proyectado {periodos["proy"][0]}-{periodos["proy"][1]}', fontsize=11)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.show()


def graficar_forzante_anual(series, escenarios, ruta):
    """Valor anual de las seis variables; el hueco es el periodo sin datos entre el observado y el proyectado."""
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.5)); axs = axs.ravel()
    for ax, v in zip(axs, fn.VARIABLES_CLIMA):
        for k in ['obs'] + list(escenarios):
            s = _anual(series[k][v], v)
            ax.plot(s.index, s.values, color='k' if k == 'obs' else _color(k), marker='o', ms=3, lw=1, label='observado' if k == 'obs' else k.upper())
        ax.set_title(f'{NOM[v]} ({UNI[v]})', fontsize=10)
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle('Valor anual de la cuenca (el hueco es el periodo sin datos entre el observado y el proyectado)', fontsize=11)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.show()


def patron_espacial(obs, proy, escenarios, ruta):
    """¿Conserva la proyección el patrón espacial del observado? Media de cada punto (pluviómetro o subcuenca): observado contra proyectado."""
    vars_ = ['pcp', 'tmax', 'tmin']
    fig, axs = plt.subplots(len(escenarios), 3, figsize=(12, 3.8 * len(escenarios)), squeeze=False)
    filas = []
    for i, e in enumerate(escenarios):
        for j, v in enumerate(vars_):
            f = (lambda d: d.groupby(d.index.year).sum().mean()) if v == 'pcp' else (lambda d: d.mean())
            xo, xp = f(obs[v]), f(proy[e][v])
            r = np.corrcoef(xo, xp)[0, 1]
            ax = axs[i, j]; ax.scatter(xo, xp, s=18, color=_color(e))
            lo, hi = min(xo.min(), xp.min()), max(xo.max(), xp.max()); ax.plot([lo, hi], [lo, hi], 'k--', lw=0.8)
            ax.set_xlabel(f'observado ({UNI[v]})'); ax.set_ylabel(f'{e.upper()} ({UNI[v]})')
            ax.set_title(f'{NOM[v]} por {"pluviómetro" if v == "pcp" else "subcuenca"}: r = {r:.2f}', fontsize=10)
            filas.append({'escenario': e, 'variable': NOM[v], 'puntos': len(xo), 'r_obs_vs_proy': r,
                          'rango_obs': xo.max() - xo.min(), 'rango_proy': xp.max() - xp.min(), 'unidad': UNI[v]})
    fig.suptitle('Media por punto: observado contra proyectado (línea punteada = igualdad)', fontsize=11)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.show()
    return pd.DataFrame(filas)


def _rachas_secas(s, umbral=1.0):
    """Longitudes (días) de las rachas consecutivas con lluvia menor que `umbral` mm."""
    seco = (s.values < umbral).astype(int)
    largos, n = [], 0
    for x in seco:
        if x:
            n += 1
        elif n:
            largos.append(n); n = 0
    if n:
        largos.append(n)
    return np.array(largos)


def estadisticos_lluvia(series, escenarios, umbral=1.0):
    """Forma de la lluvia diaria de la cuenca: % de días secos, lluvia del día húmedo, percentiles del día húmedo, máximo diario anual y rachas secas."""
    filas = []
    for k in ['obs'] + list(escenarios):
        p = series[k]['pcp'].dropna()
        hum = p[p >= umbral]
        rs = _rachas_secas(p, umbral)
        mx = p.groupby(p.index.year).max()
        filas.append({'fuente': 'observado' if k == 'obs' else k, 'dias_secos_%': 100 * (p < umbral).mean(), 'lluvia_dia_humedo_mm': hum.mean(),
                      'p95_dia_humedo_mm': hum.quantile(0.95), 'p99_dia_humedo_mm': hum.quantile(0.99), 'maximo_diario_anual_mm': mx.mean(),
                      'racha_seca_media_dias': rs.mean(), 'racha_seca_maxima_dias': rs.max()})
    return pd.DataFrame(filas)


def distancias_forzante(series, escenarios):
    """Distancia entre la distribución diaria del observado y la de cada escenario, por variable de la cuenca:
    KS = máxima diferencia entre las dos funciones de distribución acumulada (0 a 1);
    W = distancia de Wasserstein (área entre las dos distribuciones, en la unidad de la variable) y W/desv = W dividida entre la desviación estándar del observado."""
    filas = []
    for v in fn.VARIABLES_CLIMA:
        o = series['obs'][v].dropna().values
        for e in escenarios:
            p = series[e][v].dropna().values
            w = stats.wasserstein_distance(o, p)
            filas.append({'variable': NOM[v], 'escenario': e, 'KS': stats.ks_2samp(o, p).statistic, 'W': w, 'unidad': UNI_DIA[v], 'W/desv': w / o.std()})
    return pd.DataFrame(filas)


def graficar_qq(series, escenarios, ruta):
    """Gráfica cuantil-cuantil diaria, observado (x) contra proyectado (y), de las seis variables. La lluvia usa solo los días húmedos (>= 1 mm)."""
    q = np.arange(1, 100)
    fig, axs = plt.subplots(2, 3, figsize=(13, 7)); axs = axs.ravel()
    for ax, v in zip(axs, fn.VARIABLES_CLIMA):
        o = series['obs'][v].dropna()
        if v == 'pcp':
            o = o[o >= 1]
        xo = np.percentile(o, q)
        lo, hi = xo.min(), xo.max()
        for e in escenarios:
            p = series[e][v].dropna()
            if v == 'pcp':
                p = p[p >= 1]
            xp = np.percentile(p, q)
            ax.plot(xo, xp, color=_color(e), lw=1.4, label=e.upper())
            lo, hi = min(lo, xp.min()), max(hi, xp.max())
        ax.plot([lo, hi], [lo, hi], 'k--', lw=0.8)
        ax.set_title(f'{NOM[v]}{" (días húmedos)" if v == "pcp" else ""}', fontsize=10)
        ax.set_xlabel(f'observado, percentiles 1 a 99 ({UNI_DIA[v]})'); ax.set_ylabel(f'proyectado ({UNI_DIA[v]})')
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle('Cuantil-cuantil diario: observado contra proyectado (línea punteada = igualdad)', fontsize=11)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.show()


# =====================================================================================================
# C. Firmas hidrológicas
# =====================================================================================================
def leer_q_observado(estacion):
    """Caudal observado diario de una estación (cal + val de C.DIR_OBS), sin los años excluidos de la calibración (C.ANIOS_EXCLUIDOS).
    Devuelve una Serie con índice fecha, solo los días con dato; None si no hay archivos."""
    partes = []
    for suf in ('cal', 'val'):
        ruta = os.path.join(C.DIR_OBS, f'{estacion}_{suf}.csv')
        if os.path.exists(ruta):
            partes.append(fn.leer_observado(ruta))
    if not partes:
        return None
    s = pd.concat(partes).sort_index()
    s = s[~s.index.duplicated()]
    return s[~s.index.year.isin(C.ANIOS_EXCLUIDOS.get(estacion, []))].dropna()


def fuentes_caudal(est, hist, fut, q_obs, periodo):
    """Series de caudal de una estación para comparar: observado (si hay), simulado en los días con dato, simulado histórico y cada escenario
    (recortado a `periodo`). Los simulados son DataFrame fecha x miembros."""
    h = hist[f'Q_{est}']
    f = {}
    if q_obs is not None and len(q_obs):
        f['observado'] = q_obs
        f['sim_dias_obs'] = h.reindex(q_obs.index)
    f['hist'] = h
    for e in fut:
        f[e] = fn.recortar_anios(fut[e][f'Q_{est}'], *periodo)
    return f


def anios_completos(s, min_dias=300):
    """Años con al menos `min_dias` días con dato."""
    n = s.groupby(s.index.year).count()
    return n[n >= min_dias].index


def _filtro_lh(q, a, reversa):
    x = q[::-1] if reversa else q
    qf = np.zeros(len(x))
    for i in range(1, len(x)):
        qf[i] = min(max(0.0, a * qf[i - 1] + (1 + a) / 2 * (x[i] - x[i - 1])), x[i])
    b = x - qf
    return b[::-1] if reversa else b


def indice_flujo_base(s, a=0.925, min_dias=30):
    """Índice de flujo base (BFI) con el filtro de Lyne y Hollick (3 pasadas: adelante, atrás, adelante). Se aplica por tramos de días
    consecutivos de al menos `min_dias` días y se suma. BFI = suma(flujo base) / suma(caudal)."""
    s = s.asfreq('D')
    grupos = s.isna().cumsum()
    num = den = 0.0
    for _, tramo in s.groupby(grupos):
        tramo = tramo.dropna()
        if len(tramo) < min_dias:
            continue
        q = tramo.values.astype(float)
        b = _filtro_lh(_filtro_lh(_filtro_lh(q, a, False), a, True), a, False)
        num += b.sum(); den += q.sum()
    return num / den if den > 0 else np.nan


def firmas_serie(s):
    """Firmas de una serie diaria de caudal (m³/s; puede tener días sin dato). Q5, Q50, Q95: caudal que se excede el 5, 50 y 95 % del tiempo
    (Q5 = percentil 95); Q1 y Q99 igual con 1 y 99 %. Qmax_anual: promedio del máximo de cada año completo; Qmin7_anual: promedio del mínimo
    de la media móvil de 7 días de cada año completo. CV = desviación / media. Flashiness (Richards-Baker) = suma|q_t - q_t-1| / suma q_t."""
    s = s.asfreq('D')
    v = s.dropna()
    p = lambda x: float(np.percentile(v, x))
    ok = anios_completos(s)
    qmax = s.groupby(s.index.year).max().loc[ok].mean() if len(ok) else np.nan
    r7 = s.rolling(7, min_periods=7).mean()
    qmin7 = r7.groupby(r7.index.year).min().loc[ok].mean() if len(ok) else np.nan
    d = s.diff().abs()
    return {'Q1': p(99), 'Q5': p(95), 'Q50': p(50), 'Q95': p(5), 'Q99': p(1), 'Q5/Q95': p(95) / p(5), 'Qmax_anual': qmax, 'Qmin7_anual': qmin7,
            'CV': v.std() / v.mean(), 'flashiness_RB': d.sum() / s[d.notna()].sum(), 'BFI': indice_flujo_base(s)}


def tabla_firmas(fuentes_est, banda):
    """Firmas de cada estación y fuente. Con varios miembros, mediana y banda entre miembros. Devuelve filas: estacion, fuente, firma, mediana, inf, sup."""
    filas = []
    for est, fuentes in fuentes_est.items():
        for k, d in fuentes.items():
            m = pd.DataFrame([firmas_serie(c) for c in _cols(d)])
            for firma in m.columns:
                filas.append({'estacion': est, 'fuente': k, 'firma': firma, 'mediana': m[firma].median(),
                              'inf': np.percentile(m[firma], banda[0]), 'sup': np.percentile(m[firma], banda[1])})
    return pd.DataFrame(filas)


def graficar_duracion_est(fuentes_est, banda, ruta):
    """Curva de duración del caudal diario (eje y logarítmico) en cada estación: observado y simulado en los mismos días, simulado histórico y escenarios."""
    est = list(fuentes_est); ncol = 2; nf = -(-len(est) // ncol)
    fig, axes = plt.subplots(nf, ncol, figsize=(6 * ncol, 4.2 * nf), squeeze=False)
    p = np.linspace(0.5, 99.5, 199)   # sin los extremos 0 y 100 %, donde el mínimo diario puede ser 0 y el eje logarítmico se estira
    for ax, e in zip(axes.ravel(), est):
        for k, d in fuentes_est[e].items():
            curvas = np.array([np.percentile(c.dropna().values, 100 - p) for c in _cols(d)])
            if len(curvas) > 1:
                ax.fill_between(p, np.percentile(curvas, banda[0], axis=0), np.percentile(curvas, banda[1], axis=0), color=_color(k), alpha=0.2, lw=0)
            ax.plot(p, np.median(curvas, axis=0), color=_color(k), lw=1.8 if k == 'observado' else 1.3, ls=':' if k == 'observado' else '-', label=ETQ[k])
        ax.set_yscale('log'); ax.set_title(e, fontsize=10); ax.set_xlabel('probabilidad de excedencia (%)'); ax.set_ylabel('caudal diario (m³/s)')
    for ax in axes.ravel()[len(est):]:
        ax.axis('off')
    axes.ravel()[0].legend(fontsize=8, frameon=False)
    fig.suptitle('Curva de duración del caudal diario', fontsize=11)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.show()


def _extremos_anuales(d):
    """Máximo anual y mínimo anual de 7 días (años completos), mediana entre miembros. Devuelve dos Series con índice año."""
    mx, mn = [], []
    for c in _cols(d):
        s = c.asfreq('D'); ok = anios_completos(s)
        mx.append(s.groupby(s.index.year).max().loc[ok])
        r7 = s.rolling(7, min_periods=7).mean()
        mn.append(r7.groupby(r7.index.year).min().loc[ok])
    return pd.concat(mx, axis=1).median(axis=1), pd.concat(mn, axis=1).median(axis=1)


def graficar_extremos(fuentes_est, ruta):
    """Distribución entre años del caudal máximo anual (fila de arriba) y del mínimo anual de 7 días (fila de abajo), por estación y fuente."""
    est = list(fuentes_est)
    fig, axes = plt.subplots(2, len(est), figsize=(4.2 * len(est), 7), squeeze=False)
    for j, e in enumerate(est):
        ks = list(fuentes_est[e])
        ext = {k: _extremos_anuales(fuentes_est[e][k]) for k in ks}
        for i, titulo in enumerate(['Máximo anual', 'Mínimo anual de 7 días']):
            ax = axes[i, j]
            datos = [ext[k][i].dropna().values for k in ks]
            bp = ax.boxplot(datos, showfliers=False, widths=0.6, patch_artist=True, medianprops={'color': 'k'})
            for patch, k in zip(bp['boxes'], ks):
                patch.set_facecolor(_color(k)); patch.set_alpha(0.55)
            for x, d in enumerate(datos, start=1):
                ax.scatter(np.full(len(d), x) + np.random.RandomState(0).uniform(-0.12, 0.12, len(d)), d, s=9, color='k', alpha=0.5, zorder=3)
            ax.set_xticks(range(1, len(ks) + 1)); ax.set_xticklabels([ETQ[k].replace(' (días con dato)', '\n(días con dato)').replace('simulado ', 'sim. ') for k in ks], rotation=60, ha='right', fontsize=7)
            ax.set_title(f'{e}: {titulo}', fontsize=9); ax.set_ylabel('m³/s')
    fig.suptitle('Caudales extremos: un punto por año completo (mediana entre miembros del frente)', fontsize=11)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.show()


def _clim_mensual_q(d):
    return pd.concat([c.dropna().groupby(c.dropna().index.month).mean() for c in _cols(d)], axis=1)


def graficar_regimen(fuentes_est, banda, ruta):
    """Régimen estacional: caudal medio de cada mes del año en cada estación. Devuelve una tabla con el mes del pico y la relación pico/mínimo."""
    est = list(fuentes_est); ncol = 2; nf = -(-len(est) // ncol)
    fig, axes = plt.subplots(nf, ncol, figsize=(6 * ncol, 3.8 * nf), squeeze=False)
    filas = []
    for ax, e in zip(axes.ravel(), est):
        for k, d in fuentes_est[e].items():
            c = _clim_mensual_q(d).reindex(range(1, 13))
            med = c.median(axis=1)
            if c.shape[1] > 1:
                ax.fill_between(c.index, c.quantile(banda[0] / 100, axis=1), c.quantile(banda[1] / 100, axis=1), color=_color(k), alpha=0.2, lw=0)
            ax.plot(c.index, med, color=_color(k), marker='o' if k == 'observado' else None, ms=3, lw=1.3, label=ETQ[k])
            filas.append({'estacion': e, 'fuente': k, 'mes_pico': int(med.idxmax()), 'Q_mes_pico': med.max(), 'Q_mes_minimo': med.min(),
                          'pico/minimo': med.max() / med.min()})
        ax.set_xticks(range(1, 13)); ax.set_title(e, fontsize=10); ax.set_ylabel('caudal medio mensual (m³/s)')
    for ax in axes.ravel()[len(est):]:
        ax.axis('off')
    axes.ravel()[0].legend(fontsize=8, frameon=False)
    fig.suptitle('Régimen estacional del caudal', fontsize=11)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.show()
    return pd.DataFrame(filas)


def zona_de_estacion(est):
    """Zona de C.ZONAS_ET que es la cuenca aguas arriba de la estación (None si no hay)."""
    for z, d in C.ZONAS_ET.items():
        if d == {'aguas_arriba': est}:
            return z
    return None


def _q_zona(src, z):
    """Caudal (DataFrame fecha x miembros) de una zona con salida en una estación: la cuenca aguas arriba de una estación o, si resta otra, la diferencia entre las dos."""
    d = C.ZONAS_ET[z]
    q = src[f'Q_{d["aguas_arriba"]}']
    return q - src[f'Q_{d["menos"]}'] if 'menos' in d else q


def zonas_con_caudal():
    """Zonas de C.ZONAS_ET cuyo caudal se conoce (cuenca aguas arriba de una estación, o la diferencia entre dos)."""
    return [z for z, d in C.ZONAS_ET.items() if 'aguas_arriba' in d]


def coeficiente_escorrentia(q, p, area_km2, min_dias=300):
    """Coeficiente de escorrentía Q/P por miembro: lámina de caudal / lluvia, sobre los años completos. Q en m³/s; p: Serie diaria en mm; área en km².
    Lámina diaria (mm) = Q × 86.4 / área. Para un observado con huecos, el caudal anual es la media de los días con dato por los días del año.
    Devuelve un arreglo con un valor por miembro (o uno si q es una Serie)."""
    out = []
    for c in _cols(q):
        c = c.asfreq('D')
        ok = anios_completos(c, min_dias)
        dias = c.groupby(c.index.year).size()
        lamina = c.groupby(c.index.year).mean() * dias * 86.4 / area_km2
        pa = p.groupby(p.index.year).sum()
        out.append(lamina.loc[ok].sum() / pa.loc[ok].sum() if len(ok) else np.nan)
    return np.array(out)


def tabla_escorrentia(hist, fut, areas_zona, q_obs, periodo, banda, estaciones_obs):
    """Coeficiente de escorrentía de cada zona con caudal, por fuente: observado (solo las estaciones de `estaciones_obs`, donde el balance cierra),
    simulado en los días con dato, simulado histórico y escenarios. Devuelve filas: zona, fuente, mediana, inf, sup."""
    filas = []
    for z in zonas_con_caudal():
        a = areas_zona[z]
        p_h = hist[f'P_{z}']['unico']
        fuentes = {'hist': (_q_zona(hist, z), p_h)}
        est = C.ZONAS_ET[z]['aguas_arriba']
        if 'menos' not in C.ZONAS_ET[z] and est in estaciones_obs and q_obs.get(est) is not None:
            fuentes = {'observado': (q_obs[est], p_h), 'sim_dias_obs': (_q_zona(hist, z).reindex(q_obs[est].index), p_h), **fuentes}
        for e in fut:
            fuentes[e] = (fn.recortar_anios(_q_zona(fut[e], z), *periodo), fn.recortar_anios(fut[e][f'P_{z}'], *periodo)['unico'])
        for k, (q, p) in fuentes.items():
            v = coeficiente_escorrentia(q, p, a)
            filas.append({'zona': z, 'fuente': k, 'mediana': np.nanmedian(v), 'inf': np.nanpercentile(v, banda[0]), 'sup': np.nanpercentile(v, banda[1])})
    return pd.DataFrame(filas)


def graficar_escorrentia(tabla, ruta):
    """Barras del coeficiente de escorrentía por zona y fuente (barra de error = banda entre miembros)."""
    zonas = list(dict.fromkeys(tabla['zona']))
    fuentes = [k for k in ETQ if k in set(tabla['fuente'])]
    fig, ax = plt.subplots(figsize=(1.9 * len(zonas) + 3, 4.3))
    w = 0.8 / len(fuentes)
    for i, k in enumerate(fuentes):
        d = tabla[tabla['fuente'] == k].set_index('zona').reindex(zonas)
        x = np.arange(len(zonas)) + (i - (len(fuentes) - 1) / 2) * w
        ax.bar(x, d['mediana'], w, color=_color(k), label=ETQ[k], yerr=[(d['mediana'] - d['inf']).fillna(0), (d['sup'] - d['mediana']).fillna(0)], capsize=2)
    ax.set_xticks(np.arange(len(zonas))); ax.set_xticklabels(zonas, rotation=20, ha='right', fontsize=9)
    ax.set_ylabel('coeficiente de escorrentía Q / P'); ax.legend(fontsize=8, frameon=False, ncol=2)
    ax.set_title('Coeficiente de escorrentía por zona (la lluvia es la que recibe el modelo)', fontsize=10)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.show()


def graficar_indices(tabla, ruta, indices=('Q5/Q95', 'flashiness_RB', 'CV', 'BFI')):
    """Índices de forma del caudal por estación y fuente."""
    est = list(dict.fromkeys(tabla['estacion']))
    fuentes = [k for k in ETQ if k in set(tabla['fuente'])]
    fig, axes = plt.subplots(1, len(indices), figsize=(4.4 * len(indices), 4), squeeze=False)
    w = 0.8 / len(fuentes)
    for ax, ind in zip(axes.ravel(), indices):
        for i, k in enumerate(fuentes):
            d = tabla[(tabla['firma'] == ind) & (tabla['fuente'] == k)].set_index('estacion').reindex(est)
            x = np.arange(len(est)) + (i - (len(fuentes) - 1) / 2) * w
            ax.bar(x, d['mediana'], w, color=_color(k), label=ETQ[k], yerr=[(d['mediana'] - d['inf']).fillna(0), (d['sup'] - d['mediana']).fillna(0)], capsize=1.5)
        ax.set_xticks(np.arange(len(est))); ax.set_xticklabels(est, rotation=30, ha='right', fontsize=8); ax.set_title(ind, fontsize=10)
    axes.ravel()[0].legend(fontsize=7, frameon=False)
    fig.suptitle('Índices de forma del caudal diario', fontsize=11)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.show()


def distancias_caudal(fuentes_est):
    """Distancia entre distribuciones de caudal diario, por estación: simulado contra observado (días con dato) y cada escenario contra el simulado
    histórico (mismo miembro). KS = máxima diferencia entre las dos curvas de distribución acumulada; W/media = distancia de Wasserstein dividida
    entre el caudal medio de la referencia. Se da la mediana entre miembros."""
    filas = []
    for est, f in fuentes_est.items():
        pares = []
        if 'observado' in f:
            pares += [('sim_dias_obs contra observado', f['sim_dias_obs'], f['observado'])]
        pares += [(f'{e} contra hist', f[e], f['hist']) for e in f if e not in ('observado', 'sim_dias_obs', 'hist')]
        for nombre, a, ref in pares:
            ks, w = [], []
            for c in (a.columns if isinstance(a, pd.DataFrame) else [None]):
                x = (a[c] if c is not None else a).dropna().values
                r = (ref[c] if isinstance(ref, pd.DataFrame) else ref).dropna().values
                ks.append(stats.ks_2samp(x, r).statistic); w.append(stats.wasserstein_distance(x, r) / r.mean())
            filas.append({'estacion': est, 'comparacion': nombre, 'KS': np.median(ks), 'W/media': np.median(w)})
    return pd.DataFrame(filas)


# =====================================================================================================
# D. Cambios: por mes, por cuantil y en mm/año
# =====================================================================================================
def graficar_cambio_mensual(hist, fut, nombres, banda, periodo, ruta, titulo):
    """Cambio porcentual del promedio mensual (escenario frente a la referencia) para cada mes del año; mediana y banda entre miembros."""
    n = len(nombres); ncol = 2; nf = -(-n // ncol)
    fig, axes = plt.subplots(nf, ncol, figsize=(6 * ncol, 3.2 * nf), squeeze=False)
    for ax, nombre in zip(axes.ravel(), nombres):
        h = fn.climatologia_mensual(hist[nombre], nombre)
        for e in fut:
            f = fn.climatologia_mensual(fn.recortar_anios(fut[e][nombre], *periodo), nombre)
            ch = 100 * (f.values / h.values - 1) if f.shape[1] == h.shape[1] else 100 * (f.values / h.median(axis=1).values[:, None] - 1)
            ch = pd.DataFrame(ch, index=f.index)
            ax.fill_between(ch.index, ch.quantile(banda[0] / 100, axis=1), ch.quantile(banda[1] / 100, axis=1), color=_color(e), alpha=0.2, lw=0)
            ax.plot(ch.index, ch.median(axis=1), color=_color(e), marker='o', ms=3, lw=1.3, label=e.upper())
        ax.axhline(0, color='k', lw=0.6); ax.set_xticks(range(1, 13)); ax.set_title(nombre, fontsize=10); ax.set_ylabel('cambio (%)')
    for ax in axes.ravel()[n:]:
        ax.axis('off')
    axes.ravel()[0].legend(fontsize=8, frameon=False)
    fig.suptitle(f'{titulo} | {periodo[0]}-{periodo[1]} frente a la referencia', fontsize=11)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.show()


def tabla_cambio_cuantiles(hist, fut, nombres, banda, periodo, excedencias=(99, 95, 90, 75, 50, 25, 10, 5, 1)):
    """Cambio porcentual de los cuantiles del caudal diario (probabilidad de excedencia en %), por miembro. Filas: serie, escenario, excedencia, mediana, inf, sup."""
    filas = []
    for nombre in nombres:
        h = hist[nombre]
        for e in fut:
            f = fn.recortar_anios(fut[e][nombre], *periodo)
            for p in excedencias:
                ch = np.array([100 * (np.percentile(f[c].dropna(), 100 - p) / np.percentile(h[c].dropna(), 100 - p) - 1) for c in h.columns])
                filas.append({'serie': nombre, 'escenario': e, 'excedencia_%': p, 'cambio_mediana_%': np.median(ch),
                              'cambio_inf_%': np.percentile(ch, banda[0]), 'cambio_sup_%': np.percentile(ch, banda[1])})
    return pd.DataFrame(filas)


def graficar_cambio_cuantiles(tabla, ruta):
    """Cambio porcentual del caudal para cada probabilidad de excedencia (izquierda: crecidas; derecha: caudales bajos)."""
    nombres = list(dict.fromkeys(tabla['serie'])); n = len(nombres); ncol = 2; nf = -(-n // ncol)
    fig, axes = plt.subplots(nf, ncol, figsize=(6 * ncol, 3.4 * nf), squeeze=False)
    for ax, nombre in zip(axes.ravel(), nombres):
        for e in dict.fromkeys(tabla['escenario']):
            d = tabla[(tabla['serie'] == nombre) & (tabla['escenario'] == e)].sort_values('excedencia_%')
            ax.fill_between(d['excedencia_%'], d['cambio_inf_%'], d['cambio_sup_%'], color=_color(e), alpha=0.2, lw=0)
            ax.plot(d['excedencia_%'], d['cambio_mediana_%'], color=_color(e), marker='o', ms=3, lw=1.3, label=e.upper())
        ax.axhline(0, color='k', lw=0.6); ax.set_title(nombre, fontsize=10)
        ax.set_xlabel('probabilidad de excedencia (%)'); ax.set_ylabel('cambio del caudal (%)')
    for ax in axes.ravel()[n:]:
        ax.axis('off')
    axes.ravel()[0].legend(fontsize=8, frameon=False)
    fig.suptitle('Cambio del caudal por cuantil de la curva de duración', fontsize=11)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.show()


def tabla_particion(hist, fut, areas_zona, periodo, banda):
    """Partición del agua por zona y fuente, en mm/año: lluvia P, evapotranspiración ET, caudal Q (lámina), y las razones ET/P y Q/P.
    Q solo en las zonas con caudal (estación aguas arriba, o diferencia entre dos). ET y Q: mediana entre miembros y banda; P es una sola serie.
    Devuelve (tabla, cambios) con los cambios de cada escenario frente a la referencia en mm/año."""
    filas, cambios = [], []
    for z, a in areas_zona.items():
        fuentes = {'referencia': (hist, lambda d: d)}
        fuentes.update({e: (fut[e], lambda d: fn.recortar_anios(d, *periodo)) for e in fut})
        res = {}
        for k, (src, rec) in fuentes.items():
            P = float(fn.agregar(rec(src[f'P_{z}']), f'P_{z}', 'A').mean().iloc[0])
            ET = fn.agregar(rec(src[f'ET_{z}']), f'ET_{z}', 'A').mean()
            fila = {'zona': z, 'fuente': k, 'area_km2': a, 'P_mm': P, 'ET_mm': ET.median(), 'ET_inf': np.percentile(ET, banda[0]),
                    'ET_sup': np.percentile(ET, banda[1]), 'ET/P': (ET / P).median()}
            Q = None
            if z in zonas_con_caudal():
                Q = fn.agregar(rec(_q_zona(src, z)), 'Q_x', 'A').mean() * 31536.0 / a    # m³/s medio -> mm/año (365 días): Q × 86400 × 365 / (área × 1e6) × 1000
                fila.update({'Q_mm': Q.median(), 'Q_inf': np.percentile(Q, banda[0]), 'Q_sup': np.percentile(Q, banda[1]), 'Q/P': (Q / P).median()})
            res[k] = (P, ET, Q)
            filas.append(fila)
        P0, ET0, Q0 = res['referencia']
        for k in fut:
            P1, ET1, Q1 = res[k]
            c = {'zona': z, 'escenario': k, 'dP_mm': P1 - P0, 'dET_mm': (ET1 - ET0).median(), 'dET_inf': np.percentile(ET1 - ET0, banda[0]),
                 'dET_sup': np.percentile(ET1 - ET0, banda[1])}
            if Q0 is not None:
                c.update({'dQ_mm': (Q1 - Q0).median(), 'dQ_inf': np.percentile(Q1 - Q0, banda[0]), 'dQ_sup': np.percentile(Q1 - Q0, banda[1])})
            cambios.append(c)
    return pd.DataFrame(filas), pd.DataFrame(cambios)


def graficar_cambios_mm(cambios, ruta):
    """Cambio de lluvia, ET y caudal en mm/año por zona y escenario (barra de error = banda entre miembros del frente)."""
    esc = list(dict.fromkeys(cambios['escenario']))
    zonas = list(dict.fromkeys(cambios['zona']))
    fig, axes = plt.subplots(1, len(esc), figsize=(1.7 * len(zonas) * len(esc) + 2, 4.3), squeeze=False, sharey=True)
    vars_ = [('dP_mm', None, None, 'lluvia', '#4C9BE8'), ('dET_mm', 'dET_inf', 'dET_sup', 'ET', '#2E8B57'), ('dQ_mm', 'dQ_inf', 'dQ_sup', 'caudal', '#8B4513')]
    for ax, e in zip(axes.ravel(), esc):
        d = cambios[cambios['escenario'] == e].set_index('zona').reindex(zonas)
        w = 0.8 / len(vars_)
        for i, (c, lo, hi, etq, col) in enumerate(vars_):
            if c not in d:
                continue
            x = np.arange(len(zonas)) + (i - 1) * w
            err = None if lo is None else [(d[c] - d[lo]).fillna(0), (d[hi] - d[c]).fillna(0)]
            ax.bar(x, d[c], w, color=col, label=etq, yerr=err, capsize=2)
        ax.axhline(0, color='k', lw=0.6); ax.set_title(e.upper(), fontsize=10)
        ax.set_xticks(np.arange(len(zonas))); ax.set_xticklabels(zonas, rotation=30, ha='right', fontsize=8)
    axes.ravel()[0].set_ylabel('cambio (mm/año)'); axes.ravel()[0].legend(fontsize=8, frameon=False)
    fig.suptitle('Cambio de lluvia, ET y caudal por zona frente a la referencia', fontsize=11)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.show()


# =====================================================================================================
# E. Fuera del rango: las seis variables del forzante
# =====================================================================================================
def fuera_de_rango_forzante(series, escenarios, ruta):
    """Valor anual de la cuenca de las seis variables del forzante frente al rango (mínimo a máximo) observado. Devuelve una fila por escenario y variable."""
    filas = []
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.5)); axs = axs.ravel()
    for ax, v in zip(axs, fn.VARIABLES_CLIMA):
        ao = _anual(series['obs'][v], v)
        ax.axhspan(ao.min(), ao.max(), color='#cccccc', alpha=0.6, label='rango observado')
        for e in escenarios:
            ap = _anual(series[e][v], v)
            estado = np.where(ap > ao.max(), 'sobre', np.where(ap < ao.min(), 'bajo', 'dentro'))
            ax.plot(ap.index, ap.values, color=_color(e), lw=0.8)
            ax.scatter(ap.index, ap.values, s=14, color=_color(e), label=e.upper())
            filas.append({'escenario': e, 'variable': NOM[v], 'unidad': UNI[v], 'anios': len(ap), 'anios_sobre': int((estado == 'sobre').sum()),
                          'anios_bajo': int((estado == 'bajo').sum()), 'fuera_%': round(100 * (estado != 'dentro').mean(), 1),
                          'minimo_obs': ao.min(), 'maximo_obs': ao.max()})
        ax.set_title(f'{NOM[v]} ({UNI[v]})', fontsize=10)
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle('Valor anual proyectado frente al rango observado', fontsize=11)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.show()
    return pd.DataFrame(filas)
