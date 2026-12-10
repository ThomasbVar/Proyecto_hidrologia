# funciones_lstm.py
# Funciones de la exploración con LSTM. Lectura de los archivos de SWAT con las mismas reglas que tests/funciones.py
# (formato fijo, -99 = faltante), sin depender de ese módulo.

import json
import os
import re
import zipfile

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------------------------------------------
# Lectura del modelo SWAT (zip)
# ---------------------------------------------------------------------------------------------------------------
def _texto_zip(modelo_zip, nombre):
    """Texto de un archivo del zip, buscado por nombre sin importar mayúsculas ni carpeta."""
    with zipfile.ZipFile(modelo_zip) as z:
        n = [x for x in z.namelist() if x.lower().split('/')[-1] == nombre.lower()][0]
        return z.read(n).decode('latin-1')


def periodos_modelo(modelo_zip):
    """(año inicial, año final, años de calentamiento) desde el file.cio: IYR, IYR + NBYR - 1, NYSKIP."""
    t = _texto_zip(modelo_zip, 'file.cio')
    leer = lambda clave: int(re.search(r'(\d+)\s*\|\s*' + clave, t).group(1))
    iyr, nbyr, nyskip = leer('IYR'), leer('NBYR'), leer('NYSKIP')
    return iyr, iyr + nbyr - 1, nyskip


def datos_subcuencas(modelo_zip):
    """DataFrame indexado por subcuenca con el área (km2) y el pluviómetro asignado (IRGAGE), leídos de los .sub."""
    filas = {}
    with zipfile.ZipFile(modelo_zip) as z:
        for n in z.namelist():
            m = re.search(r'(^|/)(\d{5})\d{4}\.sub$', n)
            if m:
                t = z.read(n).decode('latin-1')
                area = float(re.search(r'([-\d.eE+]+)\s*\|\s*SUB_KM', t).group(1))
                gage = int(float(re.search(r'([-\d.]+)\s*\|\s*IRGAGE', t).group(1)))
                filas[int(m.group(2))] = {'area_km2': area, 'pluviometro': gage}
    return pd.DataFrame(filas).T.sort_index().astype({'area_km2': float, 'pluviometro': int})


def subcuencas_aguas_arriba(modelo_zip, archivo_saveconc):
    """Lista de subcuencas que drenan al punto saveconc indicado, recorriendo los comandos de fig.fig
    (subbasin, route, add)."""
    fig = _texto_zip(modelo_zip, 'fig.fig').splitlines()
    loc, salidas = {}, {}
    for i, l in enumerate(fig):
        t = l.split()
        if not t:
            continue
        if t[0] == 'subbasin':
            loc[int(t[2])] = {int(t[3])}
        elif t[0] == 'route':
            loc[int(t[2])] = set(loc.get(int(t[4]), set()))
        elif t[0] == 'add':
            loc[int(t[2])] = set(loc.get(int(t[3]), set())) | set(loc.get(int(t[4]), set()))
        elif t[0] == 'saveconc':
            salidas[fig[i + 1].strip()] = sorted(loc.get(int(t[2]), set()))
    return salidas[archivo_saveconc]


def _parsear_clima(lineas, ancho):
    """Líneas de datos de un archivo de clima de SWAT: AAAADDD (7 caracteres) y campos de ancho fijo.
    Devuelve (fechas, matriz); los valores -99 pasan a NaN."""
    fechas, vals = [], []
    for l in lineas:
        if len(l) < 7 or not l[:7].strip().isdigit():
            continue
        fechas.append(pd.Timestamp(int(l[:4]), 1, 1) + pd.Timedelta(days=int(l[4:7]) - 1))
        resto = l[7:].rstrip('\r\n')
        vals.append([float(resto[i * ancho:(i + 1) * ancho]) for i in range(len(resto) // ancho)])
    a = np.array(vals)
    a[a <= -98.9] = np.nan
    return pd.DatetimeIndex(fechas), a


def leer_clima_modelo(modelo_zip):
    """Lee pcp1.pcp, tmp1.tmp, slr.slr, hmd.hmd y wnd.wnd del zip.
    Devuelve {variable: DataFrame fecha x estación}:
      'pcp': columnas 1..9 (pluviómetros, en el orden del archivo)
      'tmax', 'tmin', 'rad', 'hr', 'viento': columnas 1..40 (una estación por subcuenca, en el orden de las subcuencas)."""
    out = {}
    idx, a = _parsear_clima(_texto_zip(modelo_zip, 'pcp1.pcp').splitlines()[4:], 5)
    out['pcp'] = pd.DataFrame(a, index=idx, columns=range(1, a.shape[1] + 1))
    idx, a = _parsear_clima(_texto_zip(modelo_zip, 'tmp1.tmp').splitlines()[4:], 5)
    cols = range(1, a.shape[1] // 2 + 1)
    out['tmax'] = pd.DataFrame(a[:, 0::2], index=idx, columns=cols)
    out['tmin'] = pd.DataFrame(a[:, 1::2], index=idx, columns=cols)
    for v, archivo in (('rad', 'slr.slr'), ('hr', 'hmd.hmd'), ('viento', 'wnd.wnd')):
        idx, a = _parsear_clima(_texto_zip(modelo_zip, archivo).splitlines()[1:], 8)
        out[v] = pd.DataFrame(a, index=idx, columns=range(1, a.shape[1] + 1))
    return out


def nombres_pluviometros(modelo_zip):
    """Nombres de los pluviómetros en la primera línea de pcp1.pcp, en el orden de las columnas 1..n."""
    linea = _texto_zip(modelo_zip, 'pcp1.pcp').splitlines()[0]
    return [x.strip() for x in linea.split(None, 1)[1].split(',') if x.strip()]


# ---------------------------------------------------------------------------------------------------------------
# Promedio zonal y caudal
# ---------------------------------------------------------------------------------------------------------------
def promedio_ponderado(df, pesos):
    """Promedio diario ponderado por área. df: fecha x columna; pesos: Serie con el área de cada columna.
    Si un día falta alguna columna con peso, el resultado de ese día es NaN (no se reparte el peso entre las demás)."""
    w = pesos.reindex(df.columns).fillna(0.0)
    usadas = w[w > 0].index
    valor = (df[usadas] * w[usadas]).sum(axis=1, min_count=1) / w[usadas].sum()
    return valor.where(df[usadas].notna().all(axis=1))


def clima_zonal(clima, subs, subcuencas):
    """Tabla diaria de las entradas promediadas sobre las subcuencas indicadas, ponderando por área.
    P: cada subcuenca toma la lluvia de su pluviómetro; el peso de un pluviómetro es la suma de las áreas que lo usan.
    Demás variables: la serie de cada subcuenca con su área."""
    s = subs.loc[subcuencas]
    peso_pluv = s.groupby('pluviometro')['area_km2'].sum()
    peso_sub = s['area_km2']
    tabla = pd.DataFrame({
        'P_mm': promedio_ponderado(clima['pcp'], peso_pluv),
        'Tmax_C': promedio_ponderado(clima['tmax'], peso_sub),
        'Tmin_C': promedio_ponderado(clima['tmin'], peso_sub),
        'Rad_MJm2': promedio_ponderado(clima['rad'], peso_sub),
        'HR_frac': promedio_ponderado(clima['hr'], peso_sub),
        'Viento_ms': promedio_ponderado(clima['viento'], peso_sub),
    })
    tabla.index.name = 'fecha'
    return tabla


def leer_caudal(ruta_csv):
    """Caudal observado (año, día juliano, m3/s) como Serie diaria; valores negativos o -99 pasan a NaN."""
    d = pd.read_csv(ruta_csv, header=None, names=['anio', 'dia', 'q'])
    fechas = pd.to_datetime(d['anio'].astype(str) + '-01-01') + pd.to_timedelta(d['dia'] - 1, unit='D')
    q = pd.Series(d['q'].values, index=fechas, name='Q_m3s').astype(float)
    return q.where(q >= 0)


def m3s_a_mm(q_m3s, area_km2):
    """Caudal (m3/s) a lámina equivalente (mm/día) sobre el área: q * 86400 / (área * 1e6) * 1000."""
    return q_m3s * 86400.0 / (area_km2 * 1e6) * 1000.0


# ---------------------------------------------------------------------------------------------------------------
# ET de MODIS (ventanas de 8 días)
# ---------------------------------------------------------------------------------------------------------------
def leer_et_modis(et_csv):
    """CSV Subbasin, fecha, ET_mm -> DataFrame (inicio de ventana x subcuenca) con la suma de ET de cada ventana (mm)."""
    et = pd.read_csv(et_csv, parse_dates=['fecha'])
    if et.duplicated(['Subbasin', 'fecha']).any():
        raise ValueError('el CSV de ET tiene filas repetidas (misma subcuenca y fecha)')
    return et.pivot(index='fecha', columns='Subbasin', values='ET_mm').sort_index()


def fin_ventanas(inicios):
    """Último día de cada ventana: el día antes del inicio siguiente, sin pasar del 31 de diciembre del año
    (la última ventana del año es más corta). Para la última ventana de la serie se asume la misma regla (8 días o hasta el 31-dic)."""
    inicios = pd.DatetimeIndex(inicios).sort_values()
    siguiente = list(inicios[1:]) + [inicios[-1] + pd.Timedelta(days=8)]
    return pd.DatetimeIndex([min(s - pd.Timedelta(days=1), pd.Timestamp(i.year, 12, 31)) for i, s in zip(inicios, siguiente)])


def et_zonal_diaria(et_ventanas, subs, subcuencas):
    """ET de la cuenca en mm/día y la ventana de MODIS a la que pertenece cada día.
    1) Promedio ponderado por área de las subcuencas indicadas, por ventana (mm por ventana).
    2) Valor diario = suma de la ventana / número de días de la ventana, repetido en todos sus días.
    Devuelve un DataFrame diario con columnas ET_mm y ventana_et (fecha de inicio de la ventana)."""
    w = subs.loc[subcuencas, 'area_km2']
    e = et_ventanas[subcuencas]
    et_cuenca = (e * w.values).sum(axis=1, min_count=1) / w.sum()
    et_cuenca = et_cuenca.where(e.notna().all(axis=1))
    fines = fin_ventanas(et_cuenca.index)
    partes = []
    for ini, fin, valor in zip(et_cuenca.index, fines, et_cuenca.values):
        dias = pd.date_range(ini, fin, freq='D')
        partes.append(pd.DataFrame({'ET_mm': valor / len(dias), 'ventana_et': ini}, index=dias))
    out = pd.concat(partes)
    out.index.name = 'fecha'
    return out


def sumas_por_ventana(serie_diaria, ventana):
    """Suma una serie diaria (mm/día) dentro de cada ventana de MODIS. ventana: Serie diaria con la fecha de inicio
    de la ventana de cada día. Solo cuenta ventanas con todos sus días presentes en serie_diaria (sin NaN)."""
    d = pd.DataFrame({'v': serie_diaria, 'ventana': ventana}).dropna(subset=['ventana'])
    g = d.groupby('ventana')['v']
    completa = g.count() == g.size()
    return g.sum()[completa]


# ---------------------------------------------------------------------------------------------------------------
# Normalización
# ---------------------------------------------------------------------------------------------------------------
def estadisticas_normalizacion(tabla, columnas, inicio, fin):
    """Media y desviación estándar de cada columna entre inicio y fin (fechas incluidas), ignorando NaN."""
    t = tabla.loc[inicio:fin, columnas]
    return {c: {'media': float(t[c].mean()), 'desv': float(t[c].std())} for c in columnas}


def normalizar(tabla, estadisticas):
    """z = (x - media) / desv por columna, con las estadísticas dadas. Las columnas sin estadística no cambian."""
    out = tabla.copy()
    for c, e in estadisticas.items():
        out[c] = (tabla[c] - e['media']) / e['desv']
    return out


def desnormalizar(z, estadistica):
    """x = z * desv + media (para llevar la predicción de la red a mm/día)."""
    return z * estadistica['desv'] + estadistica['media']


def guardar_json(obj, ruta):
    with open(ruta, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def cargar_datos_entrada(dir_salida):
    """Lee lo que guarda el notebook 1: (tabla normalizada, metadatos con estadísticas, variables y periodos)."""
    tabla = pd.read_csv(os.path.join(dir_salida, 'tabla_normalizada.csv'), index_col='fecha', parse_dates=['fecha', 'ventana_et'])
    with open(os.path.join(dir_salida, 'metadatos.json'), encoding='utf-8') as f:
        meta = json.load(f)
    return tabla, meta


# ---------------------------------------------------------------------------------------------------------------
# Ventanas (secuencia a uno)
# ---------------------------------------------------------------------------------------------------------------
def crear_ventanas(tabla, variables, objetivos, N, inicio, fin, exigir_objetivos=True):
    """Arma las muestras para la LSTM: para cada día objetivo t entre inicio y fin, X = las variables de los días
    t-N+1 ... t (N días consecutivos) e y = los objetivos del día t.
    La ventana puede tomar días anteriores a inicio (solo clima, nunca los objetivos de esos días).
    Se descartan las muestras con algún NaN en la ventana de entrada; con exigir_objetivos=True (entrenamiento) también
    las que tengan algún objetivo vacío. Con exigir_objetivos=False (para predecir todos los días) y puede tener NaN.
    Devuelve X (n, N, k) float32, y (n, m) float32 (m = número de objetivos) y las fechas objetivo (n,)."""
    if isinstance(objetivos, str):
        objetivos = [objetivos]
    t = tabla.sort_index()
    if not (t.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError('la tabla debe tener un día por fila, sin fechas faltantes')
    entradas = t[variables].to_numpy(dtype=np.float32)
    salida = t[objetivos].to_numpy(dtype=np.float32)
    vent = np.lib.stride_tricks.sliding_window_view(entradas, N, axis=0)    # (n_dias - N + 1, k, N)
    vent = np.transpose(vent, (0, 2, 1))                                    # (n_dias - N + 1, N, k)
    fechas_fin = t.index[N - 1:]                                            # día objetivo de cada ventana
    sel = (fechas_fin >= pd.Timestamp(inicio)) & (fechas_fin <= pd.Timestamp(fin))
    X, y, f = vent[sel], salida[N - 1:][sel], fechas_fin[sel]
    ok = ~np.isnan(X).any(axis=(1, 2))
    if exigir_objetivos:
        ok &= ~np.isnan(y).any(axis=1)
    return np.ascontiguousarray(X[ok]), y[ok], f[ok]


# ---------------------------------------------------------------------------------------------------------------
# Métricas (mismas fórmulas que src/swat_utilities/performance.py, usadas en la calibración de SWAT)
# ---------------------------------------------------------------------------------------------------------------
def metricas(obs, sim):
    """NSE, KGE (Gupta et al. 2009: r, alfa = desv_sim/desv_obs, beta = media_sim/media_obs) y PBIAS
    (100 * suma(sim - obs) / suma(obs); positivo = el modelo sobreestima). Usa solo las fechas con los dos valores."""
    d = pd.concat([pd.Series(obs, name='o'), pd.Series(sim, name='s')], axis=1).dropna()
    if len(d) < 10:
        return {'NSE': np.nan, 'KGE': np.nan, 'PBIAS': np.nan, 'n': len(d)}
    o, s = d['o'].to_numpy(float), d['s'].to_numpy(float)
    nse = 1 - ((s - o) ** 2).sum() / ((o - o.mean()) ** 2).sum()
    r = np.corrcoef(o, s)[0, 1]
    alfa = s.std() / o.std()
    beta = s.mean() / o.mean()
    kge = 1 - np.sqrt((r - 1) ** 2 + (alfa - 1) ** 2 + (beta - 1) ** 2)
    pbias = 100 * (s - o).sum() / o.sum()
    return {'NSE': nse, 'KGE': kge, 'PBIAS': pbias, 'n': len(d)}


def evaluar_q_et(pred, tabla_diaria, inicio, fin):
    """Métricas de una predicción (DataFrame diario con Q_mm y ET_mm en mm/día) contra lo observado entre inicio y fin.
    Caudal: diario, en los días con observado. ET: sumas por ventana de MODIS, solo ventanas completas en el periodo.
    Devuelve {'Q': métricas, 'ET': métricas, 'criterio': promedio de los dos KGE}."""
    p = pred.loc[inicio:fin]
    t = tabla_diaria.loc[inicio:fin]
    mq = metricas(t['Q_mm'], p['Q_mm'])
    et_obs = sumas_por_ventana(t['ET_mm'], t['ventana_et'])
    et_sim = sumas_por_ventana(p['ET_mm'].reindex(t.index), t['ventana_et'])
    met = metricas(et_obs, et_sim)
    return {'Q': mq, 'ET': met, 'criterio': (mq['KGE'] + met['KGE']) / 2}


# ---------------------------------------------------------------------------------------------------------------
# Series de SWAT (calibración final con UNSGA3) y balance anual
# ---------------------------------------------------------------------------------------------------------------
def leer_swat(calibracion_dir):
    """Lee las series guardadas por el notebook de validación de SWAT (validacion/series/) y el frente de Pareto.
    Devuelve (q, et, mejor):
      q:  DataFrame diario 2002-2018 (calibración + validación) con una columna por miembro (m3/s) y 'observado'
      et: DataFrame por inicio de ventana de MODIS con una columna por miembro (mm por ventana) y 'observado'
      mejor: nombre del miembro marcado como mejor set en frente_pareto.csv"""
    s = os.path.join(calibracion_dir, 'validacion', 'series')
    leer = lambda f: pd.read_csv(os.path.join(s, f), index_col='fecha', parse_dates=True)
    q = pd.concat([leer('cal_Q_q27040.csv'), leer('val_Q_q27040.csv')]).sort_index()
    et = pd.concat([leer('cal_ET_cuenca.csv'), leer('val_ET_cuenca.csv')]).sort_index()
    q = q[~q.index.duplicated(keep='last')]
    et = et[~et.index.duplicated(keep='last')]
    frente = pd.read_csv(os.path.join(calibracion_dir, 'calibracion', 'frente_pareto.csv'))
    mejor = frente.loc[frente['mejor'] == 1, 'miembro'].iloc[0]
    return q, et, mejor


def balance_anual(P, Q_obs, ET_anual, Q_sim=None, min_dias_q=300):
    """Balance anual en mm/año: faltante = (Q + ET) - P (positivo = sale más agua de la que entra).
    P, Q_obs, Q_sim: Series diarias en mm/día. ET_anual: Serie anual (mm/año) indexada por año.
    El caudal (observado y simulado) se calcula sobre los mismos días con observado: media de esos días x días del año.
    Un año sin al menos min_dias_q días con caudal observado queda NaN. La lluvia: media diaria x días del año.
    Devuelve un DataFrame por año con P, Q, ET, faltante y faltante en % de P."""
    anio = lambda s: s.groupby(s.index.year)
    dias = anio(pd.Series(1, index=P.index)).size()
    p = anio(P).mean() * dias
    con_q = Q_obs.notna()
    n_q = anio(con_q).sum()
    q_ref = (Q_sim if Q_sim is not None else Q_obs).reindex(P.index)
    q = anio(q_ref.where(con_q)).mean() * dias
    q = q.where(n_q.reindex(q.index) >= min_dias_q)
    et = ET_anual.reindex(p.index)
    falt = q + et - p
    return pd.DataFrame({'P_mm': p, 'Q_mm': q, 'ET_mm': et, 'faltante_mm': falt, 'faltante_%P': 100 * falt / p,
                         'dias_Q_obs': n_q.reindex(p.index)})


def et_anual_ventanas(et_ventana):
    """ET anual (mm/año) a partir de sumas por ventana de MODIS: suma de las ventanas que empiezan en cada año
    (la última ventana del año llega al 31 de diciembre)."""
    return et_ventana.groupby(et_ventana.index.year).sum(min_count=1)


# ---------------------------------------------------------------------------------------------------------------
# Gráficas
# ---------------------------------------------------------------------------------------------------------------
def _plt():
    import matplotlib.pyplot as plt
    return plt


def graficar_curvas(historial, mejor, ruta=None):
    """Curvas de la fase A por N: pérdida (entrenamiento y validación interna) y criterio por época, con la mejor época de cada N
    y la elegida (N, época) marcada. historial: DataFrame con N, epoca, perdida_entren, perdida_val, KGE_Q, KGE_ET, criterio."""
    plt = _plt()
    Ns = sorted(historial['N'].unique())
    colores = plt.cm.viridis(np.linspace(0, 0.9, len(Ns)))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for N, c in zip(Ns, colores):
        h = historial[historial['N'] == N]
        ax[0].plot(h['epoca'], h['perdida_entren'], color=c, lw=1, label=f'N={N}')
        ax[0].plot(h['epoca'], h['perdida_val'], color=c, lw=1, ls='--')
        ax[1].plot(h['epoca'], h['KGE_Q'], color=c, lw=1, label=f'N={N}')
        ax[1].plot(h['epoca'], h['KGE_ET'], color=c, lw=1, ls=':')
        ax[2].plot(h['epoca'], h['criterio'], color=c, lw=1, label=f'N={N}')
    ax[2].plot(mejor['epoca'], mejor['criterio'], 'o', mfc='none', mec='red', ms=10, label='elegido')
    ax[0].set(xlabel='época', ylabel='pérdida (MSE normalizado)', title='Pérdida: entrenamiento (—) y validación interna (--)',
              yscale='log')
    ax[1].set(xlabel='época', ylabel='KGE', title='Validación interna: KGE caudal (—) y ET (···)')
    ax[2].set(xlabel='época', ylabel='criterio', title='Criterio = (KGE caudal + KGE ET) / 2')
    for a in ax[1:]:
        a.set_ylim(max(-1, min(historial[['KGE_Q', 'KGE_ET']].min().min(), 0) - 0.05), 1)
    for a in ax:
        a.grid(alpha=0.3)
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    if ruta:
        fig.savefig(ruta, dpi=150)
    return fig


def graficar_criterio_por_n(resumen_n, ruta=None):
    """Mejor criterio de cada N en la validación interna, con el KGE de caudal y de ET en esa época."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(resumen_n))
    ax.plot(x, resumen_n['criterio'], 'o-', color='k', label='criterio')
    ax.plot(x, resumen_n['KGE_Q'], 's--', color='tab:blue', label='KGE caudal')
    ax.plot(x, resumen_n['KGE_ET'], '^--', color='tab:green', label='KGE ET')
    for i, e in enumerate(resumen_n['epoca']):
        ax.annotate(f'ép. {e}', (x[i], resumen_n['criterio'].iloc[i]), textcoords='offset points', xytext=(0, 8),
                    ha='center', fontsize=8)
    ax.set_xticks(x, [str(n) for n in resumen_n['N']])
    ax.set(xlabel='N (días de la ventana de entrada)', ylabel='KGE en validación interna (2010)', title='Elección de N')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if ruta:
        fig.savefig(ruta, dpi=150)
    return fig


def graficar_hidrogramas(pred, tabla_diaria, periodos, met, ruta=None):
    """Caudal diario y ET por ventana, observado vs LSTM, para cada periodo, con dispersión 1:1.
    periodos: {'entrenamiento': (ini, fin), 'validacion': (ini, fin)}; met: {periodo: salida de evaluar_q_et}."""
    plt = _plt()
    fig, ax = plt.subplots(len(periodos) * 2, 2, figsize=(16, 4.2 * len(periodos) * 2),
                           gridspec_kw={'width_ratios': [4, 1]})
    for i, (nombre, (ini, fin)) in enumerate(periodos.items()):
        t, p = tabla_diaria.loc[ini:fin], pred.loc[ini:fin]
        m = met[nombre]
        aq, dq = ax[2 * i]
        aq.plot(t.index, t['Q_mm'], color='k', lw=0.7, label='observado')
        aq.plot(p.index, p['Q_mm'], color='tab:blue', lw=0.7, label='LSTM')
        aq.set(ylabel='Q (mm/día)', title=f'Caudal q27040, {nombre}: KGE {m["Q"]["KGE"]:.2f}, '
                                          f'NSE {m["Q"]["NSE"]:.2f}, PBIAS {m["Q"]["PBIAS"]:.1f} %')
        aq.legend(loc='upper right')
        d = pd.concat([t['Q_mm'], p['Q_mm'].rename('s')], axis=1).dropna()
        dq.scatter(d['Q_mm'], d['s'], s=3, alpha=0.4)
        lim = [0, max(d.max().max(), 1) * 1.05]
        dq.plot(lim, lim, 'k--', lw=0.8)
        dq.set(xlim=lim, ylim=lim, xlabel='observado', ylabel='LSTM', title='1:1')
        ae, de = ax[2 * i + 1]
        eo = sumas_por_ventana(t['ET_mm'], t['ventana_et'])
        es = sumas_por_ventana(p['ET_mm'].reindex(t.index), t['ventana_et'])
        ae.plot(eo.index, eo.values, 'k.-', lw=0.7, ms=3, label='MODIS')
        ae.plot(es.index, es.values, '.-', color='tab:green', lw=0.7, ms=3, label='LSTM')
        ae.set(ylabel='ET (mm / ventana)', title=f'ET de la cuenca por ventana, {nombre}: KGE {m["ET"]["KGE"]:.2f}, '
                                                 f'NSE {m["ET"]["NSE"]:.2f}, PBIAS {m["ET"]["PBIAS"]:.1f} %')
        ae.legend(loc='upper right')
        d = pd.concat([eo.rename('o'), es.rename('s')], axis=1).dropna()
        de.scatter(d['o'], d['s'], s=6, alpha=0.6, color='tab:green')
        lim = [d.min().min() * 0.95, d.max().max() * 1.05]
        de.plot(lim, lim, 'k--', lw=0.8)
        de.set(xlim=lim, ylim=lim, xlabel='MODIS', ylabel='LSTM', title='1:1')
    for a in ax.ravel():
        a.grid(alpha=0.3)
    fig.tight_layout()
    if ruta:
        fig.savefig(ruta, dpi=150)
    return fig


def graficar_faltante(bal, tol, marcados, inicio_validacion, rango_swat=None, ruta=None):
    """Faltante anual (% de P) de lo observado, la LSTM y SWAT, con la banda de tolerancia ±tol y los años marcados.
    bal: DataFrame por año con columnas faltante_%P_obs, faltante_%P_lstm, faltante_%P_swat.
    rango_swat: DataFrame por año con mínimo y máximo entre los miembros del frente (columnas min, max), opcional."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 5.6))
    x = np.array(bal.index)
    w = 0.27
    ax.axhspan(-100 * tol, 100 * tol, color='0.85', zorder=0, label=f'cierra (±{100 * tol:.0f} % de P)')
    ax.axvspan(int(inicio_validacion[:4]) - 0.5, x.max() + 0.5, color='tab:orange', alpha=0.06, zorder=0)
    ax.bar(x - w, bal['faltante_%P_obs'], w, color='k', label='observado (Q obs + ET MODIS)')
    ax.bar(x, bal['faltante_%P_lstm'], w, color='tab:blue', label='LSTM (Q + ET simulados)')
    ax.bar(x + w, bal['faltante_%P_swat'], w, color='tab:red', label='SWAT mejor set (Q + ET simulados)')
    if rango_swat is not None:
        r = rango_swat.reindex(x)
        ax.errorbar(x + w, bal['faltante_%P_swat'], yerr=[bal['faltante_%P_swat'] - r['min'], r['max'] - bal['faltante_%P_swat']],
                    fmt='none', ecolor='darkred', capsize=2, lw=0.8, label='SWAT rango del frente')
    for a in marcados:
        if a in x:
            ax.annotate('*', (a, ax.get_ylim()[1]), ha='center', va='top', fontsize=16, color='tab:red')
    ax.axhline(0, color='k', lw=0.6)
    ax.text(int(inicio_validacion[:4]) - 0.4, ax.get_ylim()[1], 'validación', va='top', fontsize=9, color='tab:orange')
    ax.set_xticks(x, [str(a) for a in x], rotation=45)
    ax.set(ylabel='faltante = (Q + ET − P) / P  (%)',
           title='Balance anual de la cuenca de q27040 (positivo: sale más agua de la que entra; * años excluidos en SWAT)')
    ax.legend(fontsize=8, ncol=5, loc='upper center', bbox_to_anchor=(0.5, -0.16), frameon=False)
    ax.set_xlim(x.min() - 0.6, x.max() + 0.6)
    ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    if ruta:
        fig.savefig(ruta, dpi=150)
    return fig
