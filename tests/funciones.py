# funciones.py
# Funciones compartidas por los notebooks de calibración y validación.
# Las funciones de las secciones "SWAT y ET" y "del borrador" son literales del notebook que ya calibra.
import os, re, copy, json, time, zipfile, functools
import datetime as dt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from multiprocessing import Lock
from multiprocessing.pool import ThreadPool
from swat_utilities import swat_config
from swat_utilities.calibration_factory import SWATConfig, SWATProblem, Hooker
from swat_utilities.performance import Metric, read_obs_file
import config as C

# =====================================================================================
# SWAT y ET (Bloque M1 del borrador, sin cambios)
# =====================================================================================
import re, functools
import datetime as dt
import numpy as np
import pandas as pd
from multiprocessing import Lock
from multiprocessing.pool import ThreadPool
from swat_utilities import swat_config
from swat_utilities.calibration_factory import SWATProblem, Hooker
from swat_utilities.performance import Metric, read_obs_file


# ---------- información del modelo (file.cio y fig.fig) ----------
@functools.lru_cache(maxsize=16)
def _info_modelo(zip_path, mtime):
    with zipfile.ZipFile(zip_path) as z:
        nombre = [n for n in z.namelist() if n.lower().endswith('file.cio')][0]
        lineas = z.read(nombre).decode(errors='ignore').splitlines()
        fig = z.read([n for n in z.namelist() if n.lower().endswith('fig.fig')][0]).decode(errors='ignore').splitlines()
    d = {}
    for l in lineas:
        if '|' in l:
            valor, resto = l.split('|', 1)
            clave = resto.split(':')[0].strip().upper()
            if clave in ('NBYR', 'IYR', 'IDAF', 'IDAL', 'NYSKIP', 'IPRINT'):
                d[clave] = int(float(valor.strip()))
    ini = dt.datetime(d['IYR'], 1, 1) + dt.timedelta(d['IDAF'] - 1)
    fin = dt.datetime(d['IYR'] + d['NBYR'] - 1, 1, 1) + dt.timedelta(d['IDAL'] - 1)
    saveconc = [fig[i + 1].strip() for i, l in enumerate(fig) if l.split() and l.split()[0] == 'saveconc']
    # variables de salida pedidas en file.cio (lista de la sección 'Subbasin output variables')
    sub_vars = []
    for i, l in enumerate(lineas):
        if l.strip().lower().startswith('subbasin output variables'):
            sub_vars = [int(x) for x in lineas[i + 1].split()]
    d['SUB_VARS'] = sub_vars
    return d, ini, fin, saveconc

def info_modelo(zip_path):
    """-> (dict file.cio, inicio simulación, fin simulación, archivos saveconc de fig.fig)"""
    return _info_modelo(zip_path, os.path.getmtime(zip_path))

def inicio_salida(zip_path):
    """Primer día que SWAT imprime (1 de enero de IYR + NYSKIP, o IDAF si es posterior)."""
    d, ini, fin, _ = info_modelo(zip_path)
    return max(pd.Timestamp(ini), pd.Timestamp(d['IYR'] + d['NYSKIP'], 1, 1)), pd.Timestamp(fin)


# ---------- ET: lectura de output.sub y ventanas de 8 días ----------
def leer_output_sub(ruta, ini_fecha, columna='ETmm'):
    """Lee un output.sub DIARIO y devuelve (valor, area): DataFrames fecha x subcuenca.
    El archivo trae el día juliano pero NO el año, y el día y el área vienen pegados
    ('365.33722E+00' = día 365, área 0.33722); por eso el año se reconstruye contando días."""
    with open(ruta) as f:
        lineas = f.read().splitlines()
    i_cab = next(i for i, l in enumerate(lineas) if 'AREAkm2' in l)
    cab = lineas[i_cab].split()[4:]
    if columna not in cab:
        raise ValueError(f'{columna} no está en output.sub. Columnas impresas: {cab}')
    j = cab.index(columna)
    subs, dias, areas, vals = [], [], [], []
    for l in lineas[i_cab + 1:]:
        t = l.split()
        if len(t) < 5:
            continue
        m = re.match(r'^(\d+)(\.\d+E[+-]\d+)$', t[3])
        if m is None:
            raise ValueError(f'No pude separar día y área en: {l[:80]}')
        subs.append(int(t[1])); dias.append(int(m.group(1)))
        areas.append(float('0' + m.group(2))); vals.append(float(t[4 + j]))
    subs, dias = np.array(subs), np.array(dias)
    nsub = int(subs.max())
    if len(subs) % nsub != 0:
        raise ValueError('El número de filas no es múltiplo del número de subcuencas.')
    npasos = len(subs) // nsub
    fechas = pd.date_range(pd.Timestamp(ini_fecha), periods=npasos, freq='D')
    if not np.array_equal(dias, np.repeat(fechas.dayofyear.values, nsub)):
        raise ValueError('El día juliano impreso no coincide con el calendario reconstruido: '
                         'revisa la fecha de inicio (IYR + NYSKIP) o si la salida es diaria (IPRINT = 1).')
    valor = pd.DataFrame(np.array(vals).reshape(npasos, nsub), index=fechas, columns=range(1, nsub + 1))
    area = pd.DataFrame(np.array(areas).reshape(npasos, nsub), index=fechas, columns=range(1, nsub + 1))
    return valor, area

def media_ponderada_por_area(valor, area):
    return (valor * area).sum(axis=1) / area.sum(axis=1)

def suma_por_ventanas(serie_diaria, inicios):
    """Suma la serie diaria (mm/día) en cada ventana del producto (8 días; la última del año llega al 31-dic)."""
    s = serie_diaria.sort_index(); cs = s.cumsum(); out = {}
    for d in pd.to_datetime(inicios):
        fin = min(d + pd.Timedelta(days=7), pd.Timestamp(d.year, 12, 31))
        if d < s.index.min() or fin > s.index.max():
            continue
        antes = cs.loc[d - pd.Timedelta(days=1)] if d > s.index.min() else 0.0
        out[d] = cs.loc[fin] - antes
    return pd.Series(out, name='ET_sim_ventana_mm')

def cargar_et(et_csv):
    """CSV Subbasin,fecha,ET_mm -> DataFrame fecha x subcuenca (una fila por ventana de 8 días)."""
    et = pd.read_csv(et_csv, parse_dates=['fecha'])
    faltan = {'Subbasin', 'fecha', 'ET_mm'} - set(et.columns)
    if faltan:
        raise ValueError(f'Al CSV de ET le faltan columnas: {faltan}')
    if et.duplicated(['Subbasin', 'fecha']).any():
        raise ValueError('El CSV de ET tiene filas repetidas (misma subcuenca y fecha).')
    return et.pivot(index='fecha', columns='Subbasin', values='ET_mm')

def et_ventanas(valor, area, et_obs, inicio, fin):
    """DOMINIO (a): promedio de la cuenca ponderado por área.
    Devuelve (comp, comunes): comp = DataFrame con columnas observed/simulated por ventana de 8 días."""
    comunes = [s for s in et_obs.columns if s in valor.columns]
    if not comunes:
        raise ValueError('Ninguna subcuenca del CSV de ET existe en SWAT (revisa la numeración).')
    w = area.iloc[0][comunes]
    o = et_obs[comunes]
    obs_c = (o * w).sum(axis=1, min_count=1) / (o.notna() * w).sum(axis=1)   # ignora subcuencas sin dato
    sim_d = media_ponderada_por_area(valor[comunes], area[comunes])
    sim_v = suma_por_ventanas(sim_d, obs_c.loc[inicio:fin].index)
    comp = pd.concat([obs_c.rename('observed'), sim_v.rename('simulated')], axis=1, join='inner').dropna()
    return comp, comunes

class MetricSerie(Metric):
    """Metric del repositorio, pero con observados ya en memoria (serie 'observed'/'simulated' alineada)."""
    def __init__(self, comp):
        self.series = comp[['observed', 'simulated']].dropna()


# ---------- correr SWAT una vez ----------
def correr_modelo_multi(cfg, modelo_zip, params, archivos, et_obs=None):
    """Corre SWAT UNA vez y devuelve {archivo_saveconc: serie de caudal simulado}.
    Si se pasa et_obs, agrega la clave '__ET__': DataFrame observed/simulated en ventanas de 8 días."""
    m = swat_config.ModelSetup(modelo_zip)
    m.swat_dir = cfg.swat_dir
    m.temp_dir = cfg.temp_run_dir
    m.output_dir = cfg.temp_dir
    m.verbose = cfg.verbose
    m.swat_exec_name = cfg.swat_exec_name
    m.param = params

    cfg.lock.acquire()
    m.new_model_name = 'RUN{:04d}'.format(cfg.runid.get_id())
    m.prepare_swat()
    cfg.lock.release()
    try:
        m.run_swat()
        m.read_output()                      # lee TODOS los saveconc del fig.fig
        sims = {}
        for a in archivos:
            m.simulated(a, plot=False)
            sims[a] = m.sim_ts[cfg.out_var].copy()
        if et_obs is not None:
            ini, fin = inicio_salida(modelo_zip)
            valor, area = leer_output_sub(os.path.join(m.run_output_dir, 'output.sub'), ini, 'ETmm')
            sims['__ET__'], _ = et_ventanas(valor, area, et_obs, ini, fin)
    finally:
        m.remove_swat()
    return sims


# ---------- problema: caudal (varias estaciones) [+ ET] ----------
class SWATCaudalETProblem(SWATProblem):
    """Un solo juego de parámetros para VARIAS estaciones y, opcionalmente, la ET.
    sites: {'nombre': ('archivo_saveconc.dat', 'ruta/observado_cal.csv'), ...}
    pesos: {'nombre': peso} opcional; por defecto todas pesan igual.
    et_obs: DataFrame de cargar_et(); si es None el problema tiene 1 objetivo.
    Objetivo 1 (se minimiza): promedio ponderado de (1 - KGE) del caudal.
    Objetivo 2 (se minimiza): 1 - KGE de la ET (ventanas de 8 días, promedio de cuenca ponderado por área)."""

    def __init__(self, cal_config, sites, et_obs=None, pesos=None, **kwargs):
        super().__init__(cal_config, **kwargs)
        self.sites = sites
        self.et_obs = et_obs
        w = {n: (pesos or {}).get(n, 1.0) for n in sites}
        s = sum(w.values())
        self.pesos = {n: v / s for n, v in w.items()}
        esperado = 2 if et_obs is not None else 1
        if self.n_obj != esperado:
            raise ValueError(f'cfg.obj_f declara {self.n_obj} objetivo(s) pero el problema tiene {esperado}. '
                             f'Con ET: cfg.obj_f = {{"KGE": ["none", "none"]}}; sin ET: {{"KGE": "none"}}.')

    def _evaluate(self, x, out, *args, **kwargs):
        cfg = self.cal_config
        ref = cfg.cal_param
        param = {k: [x[j], ref[k][1], ref[k][2]] for j, k in enumerate(ref)}

        archivos = [a for a, _ in self.sites.values()]
        sims = correr_modelo_multi(cfg, cfg.model_file, param, archivos, self.et_obs)

        f, f_out, series, kges = [], {}, [], {}
        f_caudal = 0.0
        for nombre, (archivo, obs) in self.sites.items():
            kge = Metric(obs, sims[archivo]).get_kge('none')
            if not np.isfinite(kge):          # sin días en común o serie rota
                kge = -9.0
            kges[nombre] = kge
            f_caudal += self.pesos[nombre] * (1 - kge)
            series.append(sims[archivo])
        f.append(f_caudal)
        f_out['f1_caudal_1menosKGE'] = f_caudal          # los objetivos van PRIMERO en f_out

        extra = {}
        if self.et_obs is not None:
            comp = sims['__ET__']
            kge_et = nse_et = pb_et = -9.0
            if len(comp) >= 10:
                met = MetricSerie(comp)
                kge_et, nse_et, pb_et = met.get_kge('none'), met.get_nse('none'), met.get_pbias()
                if not np.isfinite(kge_et):
                    kge_et = -9.0
            f.append(1 - kge_et)
            f_out['f2_ET_1menosKGE'] = 1 - kge_et
            extra = {'ET_KGE': kge_et, 'ET_NSE': nse_et, 'ET_PBIAS_%': pb_et}

        for nombre, kge in kges.items():                 # informativos
            f_out['KGE_' + nombre] = kge
        f_out.update(extra)

        out['F'] = np.array(f)
        out['G'] = np.array([])

        lib = Hooker()
        lib.add_sim(f_out, param, pd.concat(series, axis=1))
        lib.set_output_dir(cfg.output_dir)


# =====================================================================================
# Del borrador: resúmenes, prueba de escritura, reconocimiento y presupuesto (sin cambios)
# =====================================================================================
def probar_escritura(cfg):
    """Prepara el modelo con CADA parámetro por separado (en el límite superior de su rango).
    No corre SWAT: solo comprueba que el código sabe escribir ese parámetro en tus archivos."""
    fallos = []
    for k, (rango, metodo, ext) in cfg.cal_param.items():
        m = swat_config.ModelSetup(cfg.model_file)
        m.swat_dir = cfg.swat_dir
        m.temp_dir = cfg.temp_run_dir
        m.output_dir = cfg.temp_dir
        m.verbose = False
        m.swat_exec_name = cfg.swat_exec_name
        m.new_model_name = 'PRUEBA_' + k
        m.param = {k: [rango[1], metodo, ext]}
        try:
            m.prepare_swat()
            print(f'{k:10s} ({ext}) OK')
        except Exception as e:
            print(f'{k:10s} ({ext}) ERROR: {type(e).__name__}: {str(e)[:90]}')
            fallos.append(k)
        finally:
            try: m.remove_swat()
            except Exception: pass
    print('\nFallan:', fallos if fallos else 'ninguno')
    return fallos


def resumen_multi(etiqueta, zip_path, sites):
    d, ini, fin, saveconc = info_modelo(zip_path)
    print(f'--- {etiqueta}: modelo listo ---')
    print('Modelo:', os.path.basename(zip_path))
    print(f'Simulado: {ini.date()} a {fin.date()}  ({d["NBYR"]} años)')
    print(f'Calentamiento (NYSKIP): {d["NYSKIP"]} años -> salida desde {ini.year + d["NYSKIP"]}')
    print('saveconc encontrados en fig.fig:', saveconc)
    for nombre, (archivo, obs_path) in sites.items():
        obs = read_obs_file(obs_path)
        ok = 'OK' if archivo in saveconc else '*** NO ESTÁ EN fig.fig ***'
        print(f'  {nombre}: archivo {archivo} [{ok}] | observados {obs.index.min().date()} a '
              f'{obs.index.max().date()} ({len(obs)} días)')


def resumen_et(etiqueta, zip_path, et_obs):
    d, ini, fin, _ = info_modelo(zip_path)
    a, b = inicio_salida(zip_path)
    ventanas = et_obs.loc[a:b]
    print(f'--- {etiqueta}: ET ---')
    print(f'IPRINT = {d["IPRINT"]} ' + ('(diaria: OK)' if d['IPRINT'] == 1 else '*** debe ser 1 (diaria) ***'))
    v = d['SUB_VARS']
    if 4 in v:
        print('Subbasin output variables:', v[:6], '... incluye 4 (ET): OK')
    elif not any(v):
        print('Subbasin output variables: todos ceros = SWAT imprime TODAS las columnas (por defecto).')
        print('  -> debería funcionar, pero comprueba con el Bloque 3b; lo recomendable es igualar al zip de calibración.')
    else:
        print('Subbasin output variables:', v[:6], '*** NO incluye 4 (ET) ***')
    print(f'CSV de ET: {et_obs.shape[1]} subcuencas, {len(et_obs)} ventanas ({et_obs.index.min().date()} a {et_obs.index.max().date()})')
    print(f'Ventanas dentro del periodo impreso ({a.date()} a {b.date()}): {len(ventanas)}')


def corrida_reconocimiento(cfg, modelo_zip, et_obs):
    """Corre SWAT una vez con los parámetros por defecto: mide el tiempo, confirma que output.sub trae la ET
    y compara la ET simulada (sumas de 8 días) con el producto, sin calibrar."""
    ini, fin = inicio_salida(modelo_zip)
    m = swat_config.ModelSetup(modelo_zip)
    m.swat_dir = cfg.swat_dir; m.temp_dir = cfg.temp_run_dir; m.output_dir = cfg.temp_dir
    m.verbose = False; m.swat_exec_name = cfg.swat_exec_name
    m.new_model_name = 'RECONOCIMIENTO'; m.param = {}
    t0 = time.time(); m.prepare_swat(); t1 = time.time()
    try:
        m.run_swat(); t2 = time.time()
        carpeta = m.run_output_dir
        print(f'Preparar el modelo: {t1 - t0:.0f} s | correr SWAT: {(t2 - t1) / 60:.1f} min')
        print('Archivos de salida grandes (MB):',
              {f: round(os.path.getsize(os.path.join(carpeta, f)) / 1e6, 1)
               for f in sorted(os.listdir(carpeta)) if f.startswith('output.') and os.path.getsize(os.path.join(carpeta, f)) > 1e5})
        with open(os.path.join(carpeta, 'output.sub')) as f:
            cab = next(l for l in f if 'AREAkm2' in l)
        print('Encabezado de output.sub:', ' '.join(cab.split()))
        valor, area = leer_output_sub(os.path.join(carpeta, 'output.sub'), ini, 'ETmm')
    finally:
        m.remove_swat()
    print(f'ET simulada leída: {valor.shape[0]} días x {valor.shape[1]} subcuencas, desde {ini.date()}')

    comp, comunes = et_ventanas(valor, area, et_obs, ini, fin)
    print(f'Subcuencas en el CSV: {et_obs.shape[1]} | en SWAT: {valor.shape[1]} | en común: {len(comunes)}')
    if len(comunes) < et_obs.shape[1]:
        print('  ATENCIÓN: faltan en SWAT:', sorted(set(et_obs.columns) - set(valor.columns))[:10])
    met = MetricSerie(comp)
    kge = met.get_kge('none')
    print(f'Ventanas de 8 días comparadas: {len(comp)}')
    print(f'Promedio por ventana (mm): producto {comp.observed.mean():.1f} | SWAT {comp.simulated.mean():.1f}')
    print(f'KGE = {kge:.2f} | NSE = {met.get_nse("none"):.2f} | PBIAS = {met.get_pbias():.1f} %')
    print(f'Componentes del KGE: r = {comp.corr().iloc[0, 1]:.2f} | '
          f'variabilidad sim/obs = {comp.simulated.std() / comp.observed.std():.2f} | '
          f'sesgo sim/obs = {comp.simulated.mean() / comp.observed.mean():.2f}')
    return comp, (t2 - t1) / 60


def presupuesto(t_ola_min, n_hilos, opciones):
    """Horas estimadas = olas por generación x generaciones x minutos por ola.
    t_ola_min: tiempo medido de una generación con población = n_hilos (Bloque 5)."""
    filas = []
    for pop, gens in opciones:
        olas = -(-pop // n_hilos)
        h = olas * gens * t_ola_min / 60
        filas.append({'población': pop, 'generaciones': gens, 'corridas': pop * gens,
                      'olas/gen': olas, 'horas': round(h, 1), 'días': round(h / 24, 2)})
    return pd.DataFrame(filas)


# =====================================================================================
# Funciones nuevas (configuración, métricas, ensemble y gráficas)
# =====================================================================================
NOMBRE_PERIODO = {'cal': 'calibración', 'val': 'validación'}


def crear_cfg(etapa):
    """Crea el SWATConfig con los valores de config.py. etapa: 'calibracion' o 'validacion'
    (separa la carpeta de salida y las carpetas temporales de cada notebook)."""
    cfg = SWATConfig()
    cfg.model_file = os.path.abspath(C.ZIP_CAL)
    cfg.swat_exec_name = C.SWAT_EXEC
    cfg.out_var = 'FLOWm^3/s'
    cfg.obj_f = {'KGE': ['none', 'none']}              # dos objetivos: caudal y ET
    cfg.verbose = False
    cfg.output_dir = os.path.abspath(f'../output/{C.NOMBRE}/{etapa}')
    cfg.temp_dir = f'/tmp/swat_runs/{C.NOMBRE}_{etapa}'
    cfg.temp_run_dir = f'/tmp/output_swat/{C.NOMBRE}_{etapa}'
    cfg.cal_param = copy.deepcopy(C.PARAMETROS)
    cfg.lock = Lock()                                  # SWATProblem lo reemplaza; la validación lo necesita
    return cfg


def armar_sitios(sufijo):
    """{estación: (archivo saveconc, ruta del CSV observado)} para sufijo 'cal' o 'val'."""
    return {n: (a, os.path.abspath(f'{C.DIR_OBS}/{n}_{sufijo}.csv')) for n, a in C.ESTACIONES.items()}


def config_actual():
    """Diccionario con la configuración vigente (se guarda en config_corrida.json)."""
    pob, gen = C.TAMANOS[C.MODO]
    zc, zv = os.path.abspath(C.ZIP_CAL), os.path.abspath(C.ZIP_VAL)
    return {'nombre': C.NOMBRE, 'cuenca': C.CUENCA, 'zip_cal': C.ZIP_CAL, 'zip_val': C.ZIP_VAL,
            'swat_exec': C.SWAT_EXEC, 'estaciones': C.ESTACIONES, 'pesos': C.PESOS, 'et_csv': C.ET_CSV,
            'parametros': C.PARAMETROS, 'modo': C.MODO, 'poblacion': pob, 'generaciones': gen,
            'n_hilos': C.N_HILOS, 'semilla': C.SEMILLA,
            'periodo_cal': [str(x.date()) for x in inicio_salida(zc)],
            'periodo_val': [str(x.date()) for x in inicio_salida(zv)]}


def comparar_con_calibracion(cfg_cal):
    """Avisa si la configuración vigente difiere de la guardada por la calibración (config_corrida.json)."""
    actual = json.loads(json.dumps(config_actual()))
    claves = ['zip_cal', 'zip_val', 'estaciones', 'pesos', 'parametros', 'periodo_cal', 'periodo_val']
    dif = [k for k in claves if actual[k] != cfg_cal.get(k)]
    if dif:
        print(f'*** AVISO: difieren de la calibración: {dif}. Revisa config.py antes de seguir.')
    else:
        print('La configuración coincide con la usada en la calibración.')


def revisar_archivos(cfg, sites, sites_val):
    """Comprueba que existan modelos, ejecutable, observados y CSV de ET; falla si falta alguno."""
    rutas = {'modelo calibración': cfg.model_file, 'modelo validación': os.path.abspath(C.ZIP_VAL),
             'ejecutable SWAT': os.path.join(cfg.swat_dir, cfg.swat_exec_name),
             'CSV de ET': os.path.abspath(C.ET_CSV)}
    for n in sites:
        rutas[f'observados {n} cal'] = sites[n][1]
        rutas[f'observados {n} val'] = sites_val[n][1]
    faltan = [k for k, r in rutas.items() if not os.path.exists(r)]
    for k, r in rutas.items():
        print(('OK    ' if os.path.exists(r) else 'FALTA ') + k)
    if faltan:
        raise FileNotFoundError(f'Faltan archivos: {faltan}')


def resumen_config(etapa, cfg, sites, sites_val, et_obs):
    """Imprime la configuración cargada: cuenca, periodos, estaciones, ET y optimización."""
    pob, gen = C.TAMANOS[C.MODO]
    zc, zv = os.path.abspath(C.ZIP_CAL), os.path.abspath(C.ZIP_VAL)
    print(f'Configuración cargada para {etapa}: cuenca {C.CUENCA} | corrida {C.NOMBRE}')
    for nombre, z in (('calibración', zc), ('validación', zv)):
        a, b = inicio_salida(z)
        print(f'Periodo con salida de SWAT, {nombre}: {a.date()} a {b.date()}')
    print(f'Estaciones de caudal: {list(C.ESTACIONES)} | pesos: {C.PESOS} (el resto pesa 1)')
    print(f'Parámetros calibrados: {len(cfg.cal_param)}')
    if etapa == 'calibración':
        print(f'Optimización UNSGA3, modo {C.MODO}: población {pob}, generaciones {gen}, '
              f'hilos {C.N_HILOS}, semilla {C.SEMILLA}')
    print(f'Carpeta de salida: {cfg.output_dir}\n')
    resumen_multi('CALIBRACIÓN', zc, sites)
    resumen_multi('VALIDACIÓN', zv, sites_val)
    resumen_et('CALIBRACIÓN', zc, et_obs)
    resumen_et('VALIDACIÓN', zv, et_obs)


def param_desde_x(cfg, x):
    """Vector x (un valor por parámetro, en el orden de cfg.cal_param) -> diccionario param de SWAT."""
    ref = cfg.cal_param
    return {k: [x[j], ref[k][1], ref[k][2]] for j, k in enumerate(ref)}


def mejor_set(F):
    """Índice de la solución más cercana al punto ideal. F: matriz (n soluciones x 2 objetivos).
    Cada objetivo se normaliza entre 0 y 1 dentro del frente y se toma la menor distancia a (0, 0)."""
    F = np.atleast_2d(F)
    rango = F.max(axis=0) - F.min(axis=0)
    rango[rango == 0] = 1.0
    Fn = (F - F.min(axis=0)) / rango
    return int(np.argmin(np.sqrt((Fn ** 2).sum(axis=1))))


# ---------- observados y métricas ----------
def leer_observado(ruta_csv):
    """CSV observado (año, día, valor) -> Serie con índice fecha, sin NaN."""
    return read_obs_file(ruta_csv)['Values']


def como_serie(sim):
    """SWAT entrega el caudal simulado como DataFrame de una columna ('Values'); lo convierte en Serie."""
    return sim.iloc[:, 0] if isinstance(sim, pd.DataFrame) else sim


def alinear(ruta_csv, sim):
    """Observado (CSV) y simulado (DataFrame de una columna o Serie) -> DataFrame con columnas
    observed y simulated en fechas comunes."""
    return pd.concat([leer_observado(ruta_csv).rename('observed'), como_serie(sim).rename('simulated')],
                     axis=1, join='inner').dropna()


def metricas(comp):
    """comp: DataFrame con columnas observed y simulated. Devuelve {'NSE', 'KGE', 'PBIAS'} (PBIAS en %,
    positivo = el modelo sobreestima). Son las mismas funciones que usa la calibración."""
    comp = comp[['observed', 'simulated']].dropna()
    if len(comp) < 10:
        return {'NSE': np.nan, 'KGE': np.nan, 'PBIAS': np.nan}
    m = MetricSerie(comp)
    return {'NSE': m.get_nse('none'), 'KGE': m.get_kge('none'), 'PBIAS': m.get_pbias()}


def evaluar(obs, ens, q=(2.5, 97.5)):
    """Métricas y banda de un ensemble.
    obs: Serie observada con índice fecha | ens: DataFrame fecha x miembros | q: percentiles de la banda.
    Devuelve (miembros, banda, fila):
      miembros: DataFrame (un miembro por fila) con NSE, KGE, PBIAS;
      banda: DataFrame con inferior, mediana y superior por fecha (banda 95PPU);
      fila: dict con mediana/mín/máx de cada métrica entre miembros, métricas de la mediana del ensemble,
            P-factor (fracción de observados dentro de la banda) y R-factor (ancho medio / desv. estándar observada)."""
    obs = obs.reindex(ens.index)
    miembros = pd.DataFrame({m: metricas(pd.DataFrame({'observed': obs, 'simulated': ens[m]}))
                             for m in ens.columns}).T.astype(float)
    miembros.index.name = 'miembro'
    banda = pd.DataFrame({'inferior': ens.quantile(q[0] / 100, axis=1),
                          'mediana': ens.median(axis=1),
                          'superior': ens.quantile(q[1] / 100, axis=1)})
    b = banda.loc[obs.dropna().index].dropna()
    o = obs.loc[b.index]
    p = float(((o >= b['inferior']) & (o <= b['superior'])).mean())
    r = float((b['superior'] - b['inferior']).mean() / o.std())
    ens_m = metricas(pd.DataFrame({'observed': obs, 'simulated': banda['mediana']}))
    fila = {'n_obs': len(o), 'miembros': ens.shape[1]}
    for k in ('NSE', 'KGE', 'PBIAS'):
        fila[f'{k}_mediana'] = miembros[k].median()
        fila[f'{k}_min'] = miembros[k].min()
        fila[f'{k}_max'] = miembros[k].max()
        fila[f'{k}_ens'] = ens_m[k]
    fila['P_factor'] = p
    fila['R_factor'] = r
    return miembros, banda, fila


# ---------- ensemble ----------
def correr_ensemble(cfg, modelo_zip, sites, et_obs, X, miembros, n_hilos):
    """Corre SWAT una vez por cada fila de X (un set de parámetros por fila, en el orden de cfg.cal_param).
    Devuelve (q, et_sim, et_observado):
      q: {estación: DataFrame fecha x miembros} con el caudal simulado (m3/s);
      et_sim: DataFrame ventana de 8 días x miembros (mm por ventana, promedio de cuenca);
      et_observado: Serie con la ET observada en esas ventanas."""
    archivos = [a for a, _ in sites.values()]

    def una(x):
        try:
            return correr_modelo_multi(cfg, modelo_zip, param_desde_x(cfg, x), archivos, et_obs)
        except Exception as e:                      # no se cae todo el ensemble por una falla puntual
            return e

    with ThreadPool(n_hilos) as pool:
        res = pool.map(una, list(X))

    # un miembro que falla en paralelo se repite solo (el modelo es determinista: el resultado es el mismo)
    for j, r in enumerate(res):
        if isinstance(r, Exception):
            print(f'{miembros[j]} falló en paralelo ({type(r).__name__}: {str(r)[:80]}); se repite solo...')
            res[j] = correr_modelo_multi(cfg, modelo_zip, param_desde_x(cfg, X[j]), archivos, et_obs)
    q = {n: pd.concat([como_serie(r[a]) for r in res], axis=1, keys=miembros) for n, (a, _) in sites.items()}
    et_sim = pd.concat([r['__ET__']['simulated'] for r in res], axis=1, keys=miembros)
    et_observado = res[0]['__ET__']['observed'].reindex(et_sim.index)
    return q, et_sim, et_observado


# ---------- gráficas ----------
def graficar_frente(todas, F, i_mejor, ruta):
    """Frente de Pareto: todas las evaluaciones, no dominadas y mejor set. Guarda PNG en ruta."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(todas['f1_caudal_1menosKGE'], todas['f2_ET_1menosKGE'], s=14, c='lightgray',
               label='todas las evaluaciones')
    ax.scatter(F[:, 0], F[:, 1], s=28, c='crimson', label='no dominadas')
    ax.scatter(F[i_mejor, 0], F[i_mejor, 1], s=130, facecolors='none', edgecolors='black',
               linewidths=2, label='mejor set')
    ax.set_xlabel('f1: caudal (1 - KGE ponderado)')
    ax.set_ylabel('f2: ET (1 - KGE)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.show()


def graficar_histogramas(X, nombres, cal_param, i_mejor, ruta):
    """Un histograma por parámetro con los valores del frente de Pareto; línea roja = mejor set.
    El eje x es el rango de calibración del parámetro. Guarda PNG en ruta."""
    n, nc = len(nombres), 4
    nf = -(-n // nc)
    fig, axes = plt.subplots(nf, nc, figsize=(3.2 * nc, 2.4 * nf))
    axes = np.atleast_1d(axes).ravel()
    for j, k in enumerate(nombres):
        lo, hi = cal_param[k][0]
        axes[j].hist(X[:, j], bins=np.linspace(lo, hi, 11), color='lightsteelblue', edgecolor='white')
        axes[j].axvline(X[i_mejor, j], color='crimson', lw=2)
        axes[j].set_xlim(lo, hi)
        axes[j].set_title(f'{k} (mejor: {X[i_mejor, j]:.3g})', fontsize=9)
    for ax in axes[n:]:
        ax.axis('off')
    fig.suptitle('Parámetros del frente de Pareto (línea roja = mejor set)')
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.show()


def graficar_obs_sim(comps, ruta):
    """Observado vs simulado con el error (sim - obs) debajo de cada serie.
    comps: {nombre: DataFrame con columnas observed y simulated}. Guarda PNG en ruta."""
    n = len(comps)
    fig = plt.figure(figsize=(12, 4.2 * n))
    gs = fig.add_gridspec(2 * n, 1, height_ratios=[3, 1] * n, hspace=0.5)
    for i, (nombre, c) in enumerate(comps.items()):
        c = c[['observed', 'simulated']].dropna()
        m = metricas(c)
        rmse = float(np.sqrt(((c['simulated'] - c['observed']) ** 2).mean()))
        a1 = fig.add_subplot(gs[2 * i])
        a2 = fig.add_subplot(gs[2 * i + 1], sharex=a1)
        a1.plot(c.index, c['observed'], 'k.', ms=3, label='observado')
        a1.plot(c.index, c['simulated'], color='crimson', lw=0.8, label='simulado')
        a1.set_title(f'{nombre} | KGE {m["KGE"]:.2f}  NSE {m["NSE"]:.2f}  '
                     f'PBIAS {m["PBIAS"]:.1f} %  RMSE {rmse:.2f}', fontsize=10)
        a1.legend(loc='upper right', fontsize=8)
        a2.plot(c.index, c['simulated'] - c['observed'], color='gray', lw=0.6)
        a2.axhline(0, color='k', lw=0.6)
        a2.set_ylabel('sim - obs')
    fig.savefig(ruta, dpi=150, bbox_inches='tight')
    plt.show()


def figura_bandas(res_per, series, ruta, unidad, per):
    """Banda 95PPU, mediana del ensemble y observado, una fila por serie.
    res_per: {serie: {'obs', 'banda', 'P', 'R'}} de un periodo | series: nombres a graficar | per: 'cal' o 'val'."""
    fig, axes = plt.subplots(len(series), 1, figsize=(12, 3 * len(series)), squeeze=False)
    axes = axes.ravel()
    for ax, nombre in zip(axes, series):
        r = res_per[nombre]
        b = r['banda']
        ax.fill_between(b.index, b['inferior'], b['superior'], color='lightsalmon', alpha=0.6,
                        label='banda 95PPU')
        ax.plot(b.index, b['mediana'], color='crimson', lw=0.8, label='mediana del ensemble')
        o = r['obs'].reindex(b.index).dropna()
        ax.plot(o.index, o, 'k.', ms=3, label='observado')
        ax.set_title(f'{nombre} | P-factor {r["P"]:.2f} | R-factor {r["R"]:.2f}', fontsize=10)
        ax.set_ylabel(unidad)
    axes[0].legend(loc='upper right', fontsize=8)
    fig.suptitle(f'Periodo de {NOMBRE_PERIODO[per]}')
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.show()


def figura_dispersion(res_per, ruta, per):
    """Observado vs mediana del ensemble, un panel por serie, con línea 1:1. Guarda PNG en ruta."""
    n = len(res_per)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 4), squeeze=False)
    for ax, (nombre, r) in zip(axes.ravel(), res_per.items()):
        c = pd.DataFrame({'observed': r['obs'], 'simulated': r['banda']['mediana']}).dropna()
        lim = [0, float(c.max().max())]
        ax.scatter(c['observed'], c['simulated'], s=5, alpha=0.5)
        ax.plot(lim, lim, 'k--', lw=0.8)
        m = metricas(c)
        ax.set_title(f'{nombre}\nKGE {m["KGE"]:.2f}  NSE {m["NSE"]:.2f}', fontsize=9)
        ax.set_xlabel('observado')
        ax.set_ylabel('simulado (mediana)')
    fig.suptitle(f'Periodo de {NOMBRE_PERIODO[per]}')
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.show()
