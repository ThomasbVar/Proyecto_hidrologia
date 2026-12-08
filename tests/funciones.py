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
        ok = 'OK' if archivo in saveconc else 'no está en fig.fig'
        print(f'  {nombre}: archivo {archivo} [{ok}] | observados {obs.index.min().date()} a '
              f'{obs.index.max().date()} ({len(obs)} días)')


def resumen_et(etiqueta, zip_path, et_obs):
    d, ini, fin, _ = info_modelo(zip_path)
    a, b = inicio_salida(zip_path)
    ventanas = et_obs.loc[a:b]
    print(f'--- {etiqueta}: ET ---')
    print(f'IPRINT = {d["IPRINT"]} ' + ('(diaria: OK)' if d['IPRINT'] == 1 else 'debe ser 1 (diaria)'))
    v = d['SUB_VARS']
    if 4 in v:
        print('Subbasin output variables:', v[:6], '... incluye 4 (ET): OK')
    elif not any(v):
        print('Subbasin output variables: todos ceros; SWAT imprime todas las columnas (valor por defecto).')
        print('  Debería funcionar; se recomienda comprobarlo con el Bloque 4 e igualar el valor al del zip de calibración.')
    else:
        print('Subbasin output variables:', v[:6], 'no incluye 4 (ET)')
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
        print('  Faltan en SWAT:', sorted(set(et_obs.columns) - set(valor.columns))[:10])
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


def crear_cfg(etapa, nombre=None):
    """Crea el SWATConfig con los valores de config.py. etapa: 'calibracion', 'validacion' o 'escenarios'
    (separa la carpeta de salida y las carpetas temporales de cada notebook). nombre: corrida cuyas salidas se usan (por defecto C.NOMBRE)."""
    nombre = nombre or C.NOMBRE
    cfg = SWATConfig()
    cfg.model_file = os.path.abspath(C.ZIP_CAL)
    cfg.swat_exec_name = C.SWAT_EXEC
    cfg.out_var = 'FLOWm^3/s'
    cfg.obj_f = {'KGE': ['none', 'none']}              # dos objetivos: caudal y ET
    cfg.verbose = False
    cfg.output_dir = os.path.abspath(f'../output/{nombre}/{etapa}')
    base = os.path.expanduser(C.DIR_TEMP)
    cfg.temp_dir = f'{base}/swat_runs/{nombre}_{etapa}'
    cfg.temp_run_dir = f'{base}/output_swat/{nombre}_{etapa}'
    cfg.cal_param = copy.deepcopy(C.PARAMETROS)
    cfg.lock = Lock()                                  # SWATProblem lo reemplaza; la validación lo necesita
    return cfg


def armar_sitios(sufijo, carpeta=None):
    """{estación: (archivo saveconc, ruta del CSV observado)} para sufijo 'cal' o 'val'.
    Sin carpeta: 'cal' lee C.DIR_OBS_CAL (observados filtrados por el notebook 0, si está definida) y 'val' lee C.DIR_OBS.
    Con carpeta: lee esa carpeta (el notebook 0 usa C.DIR_OBS para trabajar con los observados completos)."""
    if carpeta is None:
        carpeta = getattr(C, 'DIR_OBS_CAL', C.DIR_OBS) if sufijo == 'cal' else C.DIR_OBS
    return {n: (a, os.path.abspath(f'{carpeta}/{n}_{sufijo}.csv')) for n, a in C.ESTACIONES.items()}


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
        print(f'Aviso: la configuración difiere de la calibración en {dif}. Se debe revisar config.py antes de continuar.')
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
    if C.PESOS is None:
        raise RuntimeError('No existe pesos_calibracion.json. Correr antes el Bloque 9 del notebook 0 con los zips con relleno '
                           '(sufijo _pcp en config.py); ese bloque calcula los pesos y los observados filtrados.')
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


def _cortar_huecos(serie, dias=10):
    """Inserta un NaN después de cada hueco de más de `dias` días para que la línea no una los puntos a través del hueco."""
    idx = serie.index
    salto = np.where(np.diff(idx.values) > np.timedelta64(dias, 'D'))[0]
    if not len(salto):
        return serie
    extra = pd.DatetimeIndex(idx[salto] + pd.Timedelta(days=1))
    return serie.reindex(idx.union(extra))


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
        sim_l = _cortar_huecos(c['simulated'])
        a1.plot(sim_l.index, sim_l.values, color='crimson', lw=0.8, label='simulado')
        a1.set_title(f'{nombre} | KGE {m["KGE"]:.2f}  NSE {m["NSE"]:.2f}  '
                     f'PBIAS {m["PBIAS"]:.1f} %  RMSE {rmse:.2f}', fontsize=10)
        a1.legend(loc='upper right', fontsize=8)
        err_l = _cortar_huecos(c['simulated'] - c['observed'])
        a2.plot(err_l.index, err_l.values, color='gray', lw=0.6)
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


# =====================================================================================
# Balance hídrico del modelo (diagnóstico)
# =====================================================================================
COLUMNAS_BALANCE = ['PRECIPmm', 'PETmm', 'ETmm', 'SURQmm', 'GW_Qmm', 'WYLDmm', 'PERCmm']


def balance_hidrico(cfg, modelo_zip, params, sites, et_obs, etiqueta):
    """Corre SWAT una vez con 'params' ({} = valores del modelo) y devuelve el balance anual promedio de la
    cuenca (mm/año, promedio ponderado por área sobre los años completos del periodo impreso) junto con la
    comparación de ET y de caudal contra lo observado. Devuelve (balance: Serie, caudales: DataFrame)."""
    ini, fin = inicio_salida(modelo_zip)
    m = swat_config.ModelSetup(modelo_zip)
    m.swat_dir = cfg.swat_dir; m.temp_dir = cfg.temp_run_dir; m.output_dir = cfg.temp_dir
    m.verbose = False; m.swat_exec_name = cfg.swat_exec_name
    m.new_model_name = 'BALANCE'; m.param = params
    m.prepare_swat()
    try:
        m.run_swat()
        m.read_output()
        ruta = os.path.join(m.run_output_dir, 'output.sub')
        diarios = {}
        for col in COLUMNAS_BALANCE:
            try:
                valor, area = leer_output_sub(ruta, ini, col)
            except ValueError as e:
                if 'no está en output.sub' in str(e):
                    print(f'  {col} no está en output.sub; se omite.')
                    continue
                raise
            diarios[col] = media_ponderada_por_area(valor, area)
            if col == 'ETmm':
                comp_et, _ = et_ventanas(valor, area, et_obs, ini, fin)
        sim_q = {}
        for n, (a, _) in sites.items():
            m.simulated(a, plot=False)
            sim_q[n] = como_serie(m.sim_ts[cfg.out_var]).copy()
        area_km2 = float(area.iloc[0].sum())
    finally:
        m.remove_swat()

    d = pd.DataFrame(diarios)
    completos = d.groupby(d.index.year).size()
    anual = d.groupby(d.index.year).sum().loc[completos[completos >= 365].index]
    b = anual.mean()
    b['ET_obs_MODIS'] = comp_et.observed.mean() * 365.25 / 8
    b['ET_sim_ventanas'] = comp_et.simulated.mean() * 365.25 / 8
    if 'PRECIPmm' in b and 'ETmm' in b and 'WYLDmm' in b:
        b['P_menos_ET_menos_WYLD'] = b['PRECIPmm'] - b['ETmm'] - b['WYLDmm']
    b['area_km2'] = area_km2
    b['años_completos'] = len(anual)

    filas = {}
    for n, (_, ruta_obs) in sites.items():
        c = alinear(ruta_obs, sim_q[n])
        filas[n] = {'obs_m3s': c.observed.mean(), 'sim_m3s': c.simulated.mean(),
                    'sim/obs': c.simulated.mean() / c.observed.mean(), 'dias': len(c)}
    q = pd.DataFrame(filas).T
    # lámina equivalente: solo vale para la estación más aguas abajo (la de mayor caudal observado)
    sal = q['obs_m3s'].idxmax()
    k = 86400 * 365.25 / (area_km2 * 1e6) * 1000
    b['Q_obs_lamina_mm (' + sal + ')'] = q.loc[sal, 'obs_m3s'] * k
    b['Q_sim_lamina_mm (' + sal + ')'] = q.loc[sal, 'sim_m3s'] * k
    b.name = etiqueta
    return b, q


# =====================================================================================
# Balance por estación: caudal observado + ET de MODIS contra la lluvia que usa el modelo (sin correr SWAT)
# =====================================================================================
def subcuencas_aguas_arriba(modelo_zip):
    """Lee fig.fig y devuelve {archivo_saveconc: lista de subcuencas aguas arriba}.
    Comandos de fig.fig (después del código del comando): subbasin (loc, sub) | route (loc salida, tramo, loc entrada) | add (loc salida, loc 1, loc 2)."""
    with zipfile.ZipFile(modelo_zip) as z:
        fig = z.read([n for n in z.namelist() if n.lower().endswith('fig.fig')][0]).decode(errors='ignore').splitlines()
    loc = {}
    salidas = {}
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
    return salidas


def _datos_subcuencas(modelo_zip):
    """{subcuenca: (área km2, pluviómetro asignado)} desde los .sub del modelo."""
    out = {}
    with zipfile.ZipFile(modelo_zip) as z:
        for n in z.namelist():
            m = re.search(r'(^|/)(\d{5})\d{4}\.sub$', n)
            if m:
                t = z.read(n).decode(errors='ignore')
                area = float(re.search(r'([-\d.eE+]+)\s*\|\s*SUB_KM', t).group(1))
                gauge = int(float(re.search(r'([-\d.]+)\s*\|\s*IRGAGE', t).group(1)))
                out[int(m.group(2))] = (area, gauge)
    return out


def lluvia_pluviometros(modelo_zip, ini, fin):
    """Lluvia anual media (mm/año) de cada pluviómetro del .pcp del modelo entre ini y fin: Serie con índice 1..n."""
    with zipfile.ZipFile(modelo_zip) as z:
        nombre = [n for n in z.namelist() if n.lower().endswith('.pcp')][0]
        lin = z.read(nombre).decode(errors='ignore').splitlines()
    dat = [l for l in lin if re.fullmatch(r'\d{7}', l[:7])]
    n = (len(dat[0]) - 7) // 5
    P = pd.DataFrame([[float(l[7 + 5 * i:12 + 5 * i]) for i in range(n)] for l in dat],
                     index=pd.date_range(f'{dat[0][:4]}-01-01', periods=len(dat))).where(lambda x: x > -90)
    P = P.loc[ini:fin]
    p = P.sum() / (len(P) / 365.25)
    p.index = range(1, n + 1)
    return p


def balance_estaciones(modelo_zip, sites, et_obs):
    """Para cada estación de caudal compara, en mm/año sobre su área aguas arriba, el caudal observado más la ET de
    MODIS con la lluvia que le asigna el modelo. faltante = (caudal + ET) - lluvia: positivo = el balance no cierra.
    Usa el periodo impreso de SWAT. No corre SWAT."""
    ini, fin = inicio_salida(modelo_zip)
    ups = subcuencas_aguas_arriba(modelo_zip)
    sub = _datos_subcuencas(modelo_zip)
    pg = lluvia_pluviometros(modelo_zip, ini, fin)
    et_anual = et_obs.loc[ini:fin].sum() / ((fin - ini).days / 365.25 + 1 / 365.25)   # mm/año por subcuenca
    filas = {}
    for nombre, (archivo, ruta_obs) in sites.items():
        s = ups[archivo]
        a = np.array([sub[k][0] for k in s])
        area = a.sum()
        q = leer_observado(ruta_obs).loc[ini:fin].mean()
        q_mm = q * 86400 * 365.25 / (area * 1e6) * 1000
        et = float((et_anual.reindex(s).values * a).sum() / a[~np.isnan(et_anual.reindex(s).values)].sum())
        p = float(sum(pg[sub[k][1]] * sub[k][0] for k in s) / area)
        filas[nombre] = {'subcuencas': len(s), 'area_km2': area, 'caudal_mm': q_mm, 'ET_MODIS_mm': et,
                         'caudal+ET_mm': q_mm + et, 'lluvia_modelo_mm': p,
                         'faltante_mm': q_mm + et - p, 'faltante_%_lluvia': 100 * (q_mm + et - p) / p}
    return pd.DataFrame(filas).T


# =====================================================================================
# Diagnóstico de los datos de entrada (lluvia y caudal), sin correr SWAT
# =====================================================================================
def lluvia_diaria_pluviometros(modelo_zip):
    """Lluvia diaria (mm) de cada pluviómetro del .pcp del modelo: DataFrame fecha x pluviómetro (columnas 1..n).
    Los valores faltantes (-99) quedan como NaN."""
    with zipfile.ZipFile(modelo_zip) as z:
        nombre = [n for n in z.namelist() if n.lower().endswith('.pcp')][0]
        lin = z.read(nombre).decode(errors='ignore').splitlines()
    dat = [l for l in lin if re.fullmatch(r'\d{7}', l[:7])]
    n = (len(dat[0]) - 7) // 5
    fechas = pd.to_datetime([l[:4] + '-01-01' for l in dat]) + pd.to_timedelta([int(l[4:7]) - 1 for l in dat], unit='D')
    P = pd.DataFrame([[float(l[7 + 5 * i:12 + 5 * i]) for i in range(n)] for l in dat], index=fechas,
                     columns=range(1, n + 1))
    return P.where(P > -90)


def nombres_pluviometros(modelo_zip):
    """Nombres de las estaciones en la primera línea del .pcp, en el orden de las columnas 1..n."""
    with zipfile.ZipFile(modelo_zip) as z:
        nombre = [n for n in z.namelist() if n.lower().endswith('.pcp')][0]
        primera = z.read(nombre).decode(errors='ignore').splitlines()[0]
    return [s.strip() for s in primera.split(None, 1)[1].split(',') if s.strip()]


def control_pluviometros(modelo_zip, ini='2002-01-01', fin='2018-12-31', umbral=0.5, lluvia_min=50, meses_min=3):
    """Compara cada pluviómetro con la mediana de los demás, mes a mes.
    razon = lluvia mensual del pluviómetro / mediana mensual de los otros pluviómetros.
    Un mes es bajo si razon < umbral y la mediana de los otros es >= lluvia_min (mm), para no marcar meses secos.
    Una racha de al menos meses_min meses bajos seguidos se reporta como sospechosa.
    Devuelve un dict: anual (año x pluviómetro, mm), razon (mes x pluviómetro), sospechosos (una fila por racha)
    y faltante_mensual (mediana de los otros menos el pluviómetro, solo en los meses de las rachas, mm)."""
    P = lluvia_diaria_pluviometros(modelo_zip).loc[ini:fin]
    anual = P.groupby(P.index.year).sum(min_count=1)
    mensual = P.resample('MS').sum(min_count=1)
    ref = pd.DataFrame({g: mensual.drop(columns=g).median(axis=1) for g in mensual.columns})
    razon = mensual / ref
    bajo = (razon < umbral) & (ref >= lluvia_min)
    en_racha = pd.DataFrame(False, index=bajo.index, columns=bajo.columns)
    filas = []
    for g in bajo.columns:
        b, i = bajo[g].values, 0
        while i < len(b):
            if not b[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(b) and b[j + 1]:
                j += 1
            if j - i + 1 >= meses_min:
                en_racha.iloc[i:j + 1, en_racha.columns.get_loc(g)] = True
                lluv, r = mensual[g].iloc[i:j + 1].sum(), ref[g].iloc[i:j + 1].sum()
                filas.append({'pluviometro': g, 'desde': bajo.index[i].strftime('%Y-%m'), 'hasta': bajo.index[j].strftime('%Y-%m'),
                              'meses': j - i + 1, 'lluvia_pluviometro_mm': round(lluv), 'mediana_otros_mm': round(r),
                              'razon': round(lluv / r, 2), 'faltante_mm': round(r - lluv)})
            i = j + 1
    sosp = pd.DataFrame(filas, columns=['pluviometro', 'desde', 'hasta', 'meses', 'lluvia_pluviometro_mm',
                                        'mediana_otros_mm', 'razon', 'faltante_mm'])
    return {'anual': anual, 'razon': razon, 'sospechosos': sosp,
            'faltante_mensual': (ref - mensual).where(en_racha)}


def impacto_pluviometros(modelo_zip, control):
    """Lluvia que le falta a cada pluviómetro sospechoso, por año, y su equivalente en mm sobre toda la cuenca
    (faltante x área de las subcuencas que usan ese pluviómetro / área total). Es una cota aproximada: la mediana de los otros
    pluviómetros no es la lluvia verdadera del pluviómetro, que depende de su altura y ubicación."""
    sub = _datos_subcuencas(modelo_zip)
    area_tot = sum(a for a, _ in sub.values())
    f = control['faltante_mensual']
    filas = []
    for g in f.columns:
        por_ano = f[g].groupby(f.index.year).sum(min_count=1).dropna()
        if por_ano.empty:
            continue
        asignadas = sorted(k for k, (a, gg) in sub.items() if gg == g)
        km2 = sum(sub[k][0] for k in asignadas)
        for y, v in por_ano.items():
            filas.append({'pluviometro': g, 'año': y, 'faltante_en_pluviometro_mm': round(v),
                          'subcuencas': asignadas, 'area_km2': round(km2), 'equivale_sobre_cuenca_mm': round(v * km2 / area_tot)})
    return pd.DataFrame(filas, columns=['pluviometro', 'año', 'faltante_en_pluviometro_mm', 'subcuencas', 'area_km2',
                                        'equivale_sobre_cuenca_mm'])


def balance_anual(periodos, et_obs, alta='q27010', salida='q27040'):
    """Balance año por año, en mm sobre el área de cada dominio, sin correr SWAT.
    periodos: {'cal': (zip del modelo, sites), 'val': (zip del modelo, sites_val)}.
    Dominios: cada estación de caudal (su cuenca aguas arriba) y 'tramo_final' = cuenca de la salida menos la de la estación alta.
    Para el tramo final el caudal es la diferencia entre los caudales observados de la salida y de la estación alta, en los días en que
    ambas tienen dato (se ignora el tiempo de viaje, que es de horas).
    faltante = caudal + ET - lluvia (positivo: sale más agua de la que entra); coef = caudal / lluvia.
    El caudal anual es el promedio de los días con dato escalado al año completo; n_q es el número de esos días.
    La ET anual suma las ventanas de 8 días de MODIS que caen dentro del año."""
    filas = []
    for per, (zip_, sites) in periodos.items():
        z = os.path.abspath(zip_)
        ini, fin = inicio_salida(z)
        ups, sub, P = subcuencas_aguas_arriba(z), _datos_subcuencas(z), lluvia_diaria_pluviometros(z)
        obs = {n: leer_observado(r) for n, (a, r) in sites.items()}
        dominios = {n: sorted(ups[a]) for n, (a, r) in sites.items()}
        dominios['tramo_final'] = sorted(set(dominios[salida]) - set(dominios[alta]))
        for y in range(ini.year, fin.year + 1):
            a, b = pd.Timestamp(y, 1, 1), pd.Timestamp(y, 12, 31)
            dias = (b - a).days + 1
            pg = P.loc[a:b].sum()
            et_y = et_obs.loc[a:b].sum()
            for nombre, subs in dominios.items():
                areas = np.array([sub[k][0] for k in subs])
                area = areas.sum()
                lluvia = float(sum(pg[sub[k][1]] * sub[k][0] for k in subs) / area)
                v = et_y.reindex(subs).values
                m = ~np.isnan(v)
                et = float((v[m] * areas[m]).sum() / areas[m].sum()) if m.any() else np.nan
                if nombre == 'tramo_final':
                    d = pd.concat([obs[salida].loc[a:b], obs[alta].loc[a:b]], axis=1, join='inner').dropna()
                    q_m3s, n_q = (d.iloc[:, 0] - d.iloc[:, 1]).mean(), len(d)
                else:
                    q = obs[nombre].loc[a:b]
                    q_m3s, n_q = q.mean(), len(q)
                q_mm = q_m3s * 86400 * dias / (area * 1e6) * 1000 if n_q else np.nan
                filas.append({'periodo': per, 'año': y, 'dominio': nombre, 'area_km2': round(area), 'lluvia_mm': lluvia,
                              'caudal_mm': q_mm, 'ET_mm': et, 'faltante_mm': q_mm + et - lluvia,
                              'faltante_%_lluvia': 100 * (q_mm + et - lluvia) / lluvia, 'coef_escorrentia': q_mm / lluvia, 'n_q': n_q})
    return pd.DataFrame(filas)


def grafica_balance_anual(tabla, dominios, ruta):
    """Fila superior: faltante anual (mm) por dominio; fila inferior: coeficiente de escorrentía (caudal / lluvia)."""
    fig, ax = plt.subplots(2, len(dominios), figsize=(5 * len(dominios), 6.5), sharex=True)
    for j, d in enumerate(dominios):
        t = tabla[tabla['dominio'] == d].sort_values('año')
        col = ['#4C72B0' if p == 'cal' else '#DD8452' for p in t['periodo']]
        ax[0, j].bar(t['año'], t['faltante_mm'], color=col)
        ax[0, j].axhline(0, color='k', lw=0.8)
        ax[0, j].set_title(f'{d} ({int(t["area_km2"].iloc[0])} km2)', fontsize=10)
        ax[1, j].plot(t['año'], t['coef_escorrentia'], 'o-', color='0.3')
        ax[1, j].axhline(1, color='r', ls='--', lw=0.8)
        ax[1, j].set_xlabel('año')
        ax[1, j].tick_params(axis='x', rotation=90)
        ax[0, j].set_ylim(min(t['faltante_mm'].min(), 0) * 1.1, max(t['faltante_mm'].max(), 0) * 1.1)
    ax[0, 0].set_ylabel('caudal + ET - lluvia (mm/año)')
    ax[1, 0].set_ylabel('caudal / lluvia')
    from matplotlib.patches import Patch
    ax[0, -1].legend(handles=[Patch(color='#4C72B0', label='calibración'), Patch(color='#DD8452', label='validación')], fontsize=8)
    anios = sorted(tabla['año'].unique())
    for a_ in ax.flat:
        a_.set_xticks(anios[::2])
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    return fig


def grafica_balance_1a1(tabla, dominios, tol, ruta):
    """Un panel por dominio: caudal + ET (eje y) contra lluvia (eje x), un punto por año, en mm.
    La línea 1:1 es el balance cerrado; la banda gris es la tolerancia tol (fracción de la lluvia) por ruido de medición.
    Puntos por encima de la banda: sale más agua de la que entra. Por debajo: entra más de la que sale.
    Se rotula el año de cada punto fuera de la banda."""
    fig, ax = plt.subplots(1, len(dominios), figsize=(4.6 * len(dominios), 4.4))
    ax = np.atleast_1d(ax)
    for a_, d in zip(ax, dominios):
        t = tabla[tabla['dominio'] == d].dropna(subset=['caudal_mm', 'ET_mm', 'lluvia_mm'])
        x, y = t['lluvia_mm'].values, (t['caudal_mm'] + t['ET_mm']).values
        lim = [min(x.min(), y.min()) * 0.9, max(x.max(), y.max()) * 1.08]
        xs = np.array(lim)
        a_.fill_between(xs, xs * (1 - tol), xs * (1 + tol), color='0.88', label=f'±{tol:.0%} de la lluvia')
        a_.plot(xs, xs, 'k-', lw=0.8, label='balance cerrado (1:1)')
        col = ['#4C72B0' if p == 'cal' else '#DD8452' for p in t['periodo']]
        a_.scatter(x, y, c=col, s=28, zorder=3)
        for xi, yi, an in zip(x, y, t['año']):
            if abs(yi - xi) > tol * xi:
                a_.annotate(str(an), (xi, yi), fontsize=7, xytext=(3, 3), textcoords='offset points')
        a_.set_xlim(lim); a_.set_ylim(lim)
        a_.set_title(f'{d} ({int(t["area_km2"].iloc[0])} km2)', fontsize=10)
        a_.set_xlabel('lluvia (mm/año)')
    ax[0].set_ylabel('caudal + ET (mm/año)')
    from matplotlib.patches import Patch
    h, _ = ax[0].get_legend_handles_labels()
    ax[-1].legend(handles=h + [Patch(color='#4C72B0', label='calibración'), Patch(color='#DD8452', label='validación')], fontsize=7, loc='lower right')
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    return fig


def grafica_razon_pluviometros(razon, nombres, ruta, vmax=2.0):
    """Mapa de calor: lluvia mensual de cada pluviómetro / mediana de los otros (1 = igual; cerca de 0 = casi no registra)."""
    fig, ax = plt.subplots(figsize=(14, 3.8))
    im = ax.imshow(razon.T.values, aspect='auto', cmap='RdYlBu', vmin=0, vmax=vmax)
    ax.set_yticks(range(len(razon.columns)))
    ax.set_yticklabels([f'{g} {nombres[g - 1]}' for g in razon.columns], fontsize=8)
    anios = [i for i, t in enumerate(razon.index) if t.month == 1]
    ax.set_xticks(anios)
    ax.set_xticklabels([razon.index[i].year for i in anios], fontsize=8)
    fig.colorbar(im, ax=ax, label='razón mensual')
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    return fig


def grafica_doble_masa(modelo_zip, nombres, ruta, ini='2002-01-01', fin='2018-12-31'):
    """Curva de masa doble: lluvia acumulada de cada pluviómetro contra la acumulada del promedio de los otros.
    Una línea recta indica consistencia; un cambio de pendiente indica un tramo donde el pluviómetro registró distinto."""
    P = lluvia_diaria_pluviometros(modelo_zip).loc[ini:fin]
    n = P.shape[1]
    filas = int(np.ceil(n / 3))
    fig, ax = plt.subplots(filas, 3, figsize=(12, 3.6 * filas))
    for k, g in enumerate(P.columns):
        a = ax.flat[k]
        x = P.drop(columns=g).mean(axis=1).fillna(0).cumsum()
        y = P[g].fillna(0).cumsum()
        a.plot(x, y, color='C0')
        a.plot([0, x.iloc[-1]], [0, y.iloc[-1]], 'k--', lw=0.7)
        a.set_title(f'{g} {nombres[g - 1]}', fontsize=9)
        a.set_xlabel('acumulada de los otros (mm)', fontsize=8)
        a.set_ylabel('acumulada del pluviómetro (mm)', fontsize=8)
    for a in list(ax.flat)[n:]:
        a.axis('off')
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    return fig


# =====================================================================================
# Relleno de un pluviómetro dañado (método de la razón normal, Paulhus y Kohler 1952)
# =====================================================================================
def rellenar_pluviometro(zip_origen, zip_destino, pluviometro, desde, hasta, n_vecinos=3, ini_ref='2002-01-01',
                         carpeta_log=None):
    """Reemplaza la lluvia diaria de un pluviómetro entre desde y hasta con una estimación por razón normal y escribe un zip nuevo.
    Cada día se estima como el promedio de n_vecinos pluviómetros, cada uno multiplicado por (promedio mensual del pluviómetro /
    promedio mensual del vecino). Los vecinos son los de mayor correlación mensual con el pluviómetro, y las correlaciones y los
    promedios se calculan con los meses fuera de la racha dañada (desde ini_ref). El resto del .pcp no cambia.
    El zip nuevo conserva el original como '<nombre>.original' y, si se da carpeta_log, se guarda un CSV con cada día cambiado
    (valor original y valor nuevo). Devuelve un dict con vecinos, correlaciones, factores y totales (mm) antes y después."""
    with zipfile.ZipFile(zip_origen) as z:
        nombre = [n for n in z.namelist() if n.lower().endswith('.pcp')][0]
        texto = z.read(nombre).decode('latin1')
    lineas = texto.splitlines(keepends=True)
    P = lluvia_diaria_pluviometros(zip_origen)
    g = pluviometro
    M = P.loc[ini_ref:].resample('MS').sum(min_count=1)
    malo = (M.index >= pd.Timestamp(desde).replace(day=1)) & (M.index <= pd.Timestamp(hasta))
    buenos = M.loc[~malo]
    cor = buenos.corr()[g].drop(g).sort_values(ascending=False)
    vecinos = list(cor.index[:n_vecinos])
    media = buenos.mean()
    factores = pd.Series({v: media[g] / media[v] for v in vecinos})
    dias = P.loc[desde:hasta].index
    est = (P.loc[dias, vecinos] * factores.values).mean(axis=1).round(1)
    nuevo = est.where(est.notna(), P.loc[dias, g]).clip(lower=0)
    fecha_linea = {}
    for i, l in enumerate(lineas):
        if re.fullmatch(r'\d{7}', l[:7]):
            fecha_linea[pd.Timestamp(l[:4] + '-01-01') + pd.Timedelta(days=int(l[4:7]) - 1)] = i
    a, b = 7 + 5 * (g - 1), 7 + 5 * g
    for f, v in nuevo.items():
        txt = '{:5.1f}'.format(v)
        if len(txt) != 5:
            raise ValueError(f'Valor fuera de formato en {f.date()}: {txt}')
        i = fecha_linea[f]
        lineas[i] = lineas[i][:a] + txt + lineas[i][b:]
    nuevo_texto = ''.join(lineas)
    with zipfile.ZipFile(zip_origen) as zin, zipfile.ZipFile(zip_destino, 'w', zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            zout.writestr(info, nuevo_texto.encode('latin1') if info.filename == nombre else data)
        zout.writestr(nombre + '.original', texto.encode('latin1'))
    log = pd.DataFrame({'fecha': dias, 'original': P.loc[dias, g].values, 'nuevo': nuevo.values})
    if carpeta_log:
        os.makedirs(carpeta_log, exist_ok=True)
        log.to_csv(os.path.join(carpeta_log, f'relleno_pluviometro_{g}_{os.path.basename(zip_destino)}.csv'), index=False)
    return {'pluviometro': g, 'desde': desde, 'hasta': hasta, 'vecinos': vecinos, 'correlaciones': cor.loc[vecinos].round(2).to_dict(),
            'factores': factores.round(3).to_dict(), 'dias_cambiados': int((log['original'] != log['nuevo']).sum()),
            'mm_original': round(float(log['original'].sum())), 'mm_nuevo': round(float(log['nuevo'].sum()))}


# =====================================================================================
# Regla de años válidos y pesos de las estaciones (se calcula con el balance anual, no a criterio)
# =====================================================================================
def anios_validos(tab, estaciones, periodo='cal', umbral_pct=25.0, min_dias=300, fraccion_min=0.5, margen=3.0):
    """Clasifica cada estación y año del periodo con la tabla de balance_anual y calcula los pesos.
    Estado de cada estación y año:
      'sin evaluar': menos de min_dias con caudal observado (el balance no es confiable); los datos se conservan.
      'excluido':    el faltante (caudal + ET - lluvia) supera umbral_pct % de la lluvia, es decir, sale más agua de la que entra;
                     sus días de caudal se quitan de la función objetivo. Un excedente de lluvia (faltante negativo) no se excluye,
                     porque puede ser real (pérdidas profundas).
      'válido':      el resto.
    Una estación es de control (peso 0) si menos de fraccion_min de sus años evaluados son válidos; los pesos de las demás son
    proporcionales a su número de años válidos. cerca_del_umbral marca los años a menos de margen puntos del umbral.
    Devuelve (detalle, resumen)."""
    t = tab[(tab['periodo'] == periodo) & (tab['dominio'].isin(estaciones))].copy()
    t['estado'] = np.where(t['n_q'] < min_dias, 'sin evaluar', np.where(t['faltante_%_lluvia'] <= umbral_pct, 'válido', 'excluido'))
    t['cerca_del_umbral'] = (t['faltante_%_lluvia'] - umbral_pct).abs() <= margen
    filas = []
    for n in estaciones:
        e = t.loc[t['dominio'] == n, 'estado']
        v, x = int((e == 'válido').sum()), int((e == 'excluido').sum())
        frac = v / (v + x) if v + x else 0.0
        filas.append({'estacion': n, 'validos': v, 'excluidos': x, 'sin_evaluar': int((e == 'sin evaluar').sum()),
                      'fraccion_valida': round(frac, 2), 'control': frac < fraccion_min})
    res = pd.DataFrame(filas).set_index('estacion')
    base = res['validos'].where(~res['control'], 0)
    if base.sum() == 0:
        raise ValueError('Ninguna estación cumple la regla; revisar el umbral o los datos.')
    res['peso'] = (base / base.sum()).round(3)
    return t.sort_values(['dominio', 'año']), res


def filtrar_observados(sitios_cal, detalle, resumen, carpeta_destino, sitios_val=None):
    """Escribe en carpeta_destino los CSV de calibración sin los años 'excluidos' (solo para las estaciones que pesan; las de
    control se dejan completas para ver su desempeño real) y copia los de validación sin cambios.
    Devuelve {estación: (años quitados, días quitados)}."""
    os.makedirs(carpeta_destino, exist_ok=True)
    quitados = {}
    for n, (a, ruta) in sitios_cal.items():
        excl = set()
        if n in resumen.index and not resumen.loc[n, 'control']:
            excl = set(detalle.loc[(detalle['dominio'] == n) & (detalle['estado'] == 'excluido'), 'año'])
        with open(ruta) as f:
            lineas = [l for l in f.readlines() if l.strip()]
        mant = [l for l in lineas if int(l.split(',')[0]) not in excl]
        with open(os.path.join(carpeta_destino, f'{n}_cal.csv'), 'w') as f:
            f.writelines(mant)
        quitados[n] = (sorted(int(y) for y in excl), len(lineas) - len(mant))
    for n, (a, ruta) in (sitios_val or {}).items():
        with open(ruta) as f, open(os.path.join(carpeta_destino, f'{n}_val.csv'), 'w') as g:
            g.write(f.read())
    return quitados


def filtrar_observados_fijo(sitios_cal, excluidos, carpeta_destino, sitios_val=None):
    """Escribe en carpeta_destino los CSV de calibración sin los años de excluidos ({estación: [años]}) y copia los de validación
    sin cambios. Devuelve {estación: (años quitados, días quitados)}."""
    os.makedirs(carpeta_destino, exist_ok=True)
    quitados = {}
    for n, (a, ruta) in sitios_cal.items():
        excl = set(excluidos.get(n, []))
        with open(ruta) as f:
            lineas = [l for l in f.readlines() if l.strip()]
        mant = [l for l in lineas if int(l.split(',')[0]) not in excl]
        with open(os.path.join(carpeta_destino, f'{n}_cal.csv'), 'w') as f:
            f.writelines(mant)
        quitados[n] = (sorted(excl), len(lineas) - len(mant))
    for n, (a, ruta) in (sitios_val or {}).items():
        with open(ruta) as f, open(os.path.join(carpeta_destino, f'{n}_val.csv'), 'w') as g:
            g.write(f.read())
    return quitados


def metricas_anios_excluidos(sims, sitios_completos, excluidos):
    """Métricas del simulado en los años que se excluyeron de la calibración, con los observados completos.
    sims: salida de correr_modelo_multi; sitios_completos: armar_sitios('cal', C.DIR_OBS); excluidos: {estación: [años]}."""
    comps = {}
    for n, (a, obs) in sitios_completos.items():
        yrs = excluidos.get(n, [])
        if yrs:
            c = alinear(obs, sims[a])
            c = c[c.index.year.isin(yrs)]
            if len(c):
                comps[n] = c
    return pd.DataFrame({n: metricas(c) for n, c in comps.items()}).T


# =====================================================================================
# Escenarios climáticos (notebook 3)
# =====================================================================================
VARIABLES_CLIMA = ['pcp', 'tmax', 'tmin', 'solar', 'humedad', 'viento']
UNIDADES_CLIMA = {'pcp': 'mm/día', 'tmax': '°C', 'tmin': '°C', 'solar': 'MJ/m²/día', 'humedad': 'fracción 0-1', 'viento': 'm/s'}
RANGOS_CLIMA = {'pcp': (0, 500), 'tmax': (0, 50), 'tmin': (-10, 35), 'solar': (0, 40), 'humedad': (0, 1), 'viento': (0, 30)}
# archivo del modelo, ancho de cada campo, decimales y campos por estación de cada variable
FORMATO_CLIMA = {'pcp': ('pcp1.pcp', 5, 1), 'tmp': ('tmp1.tmp', 5, 1), 'solar': ('slr.slr', 8, 3),
                 'humedad': ('hmd.hmd', 8, 3), 'viento': ('wnd.wnd', 8, 3)}
AGREGACION = {'Q': 'mean', 'ET': 'sum', 'P': 'sum', 'Tmax': 'mean', 'Tmin': 'mean'}   # cómo se agrega cada serie a mes o año
UNIDAD_SERIE = {'Q': 'm³/s', 'ET': 'mm', 'P': 'mm', 'Tmax': '°C', 'Tmin': '°C'}


def _texto_zip(modelo_zip, nombre):
    with zipfile.ZipFile(modelo_zip) as z:
        n = [x for x in z.namelist() if x.lower().split('/')[-1] == nombre.lower()][0]
        return z.read(n).decode('latin-1')


def nombres_estaciones(modelo_zip):
    """{'pcp': nombres de los pluviómetros (orden de pcp1.pcp), 'sub': ['sub01', ..., 'subNN']}.
    Las estaciones de temperatura, radiación, humedad y viento son una por subcuenca, en el orden de las subcuencas."""
    nsub = len(_datos_subcuencas(modelo_zip))
    return {'pcp': nombres_pluviometros(modelo_zip), 'sub': [f'sub{k:02d}' for k in range(1, nsub + 1)]}


def _parsear_clima(lineas, ancho, n_campos):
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
    """Lee los archivos de clima del modelo (pcp1.pcp, tmp1.tmp, slr.slr, hmd.hmd, wnd.wnd).
    Devuelve {variable: DataFrame fecha x estación} con las variables de VARIABLES_CLIMA; -99 pasa a NaN."""
    est = nombres_estaciones(modelo_zip)
    out = {}
    f, w, _ = FORMATO_CLIMA['pcp']
    idx, a = _parsear_clima(_texto_zip(modelo_zip, f).splitlines()[4:], w, 1)
    out['pcp'] = pd.DataFrame(a, index=idx, columns=est['pcp'])
    f, w, _ = FORMATO_CLIMA['tmp']
    idx, a = _parsear_clima(_texto_zip(modelo_zip, f).splitlines()[4:], w, 2)
    out['tmax'] = pd.DataFrame(a[:, 0::2], index=idx, columns=est['sub'])
    out['tmin'] = pd.DataFrame(a[:, 1::2], index=idx, columns=est['sub'])
    for v in ('solar', 'humedad', 'viento'):
        f, w, _ = FORMATO_CLIMA[v]
        idx, a = _parsear_clima(_texto_zip(modelo_zip, f).splitlines()[1:], w, 1)
        out[v] = pd.DataFrame(a, index=idx, columns=est['sub'])
    return out


def _ruta_csv_clima(carpeta, variable, estacion):
    """Ruta del CSV de una variable y estación. Acepta <carpeta>/<variable>_<estación>.csv, <carpeta>/<variable>/<estación>.csv
    y <carpeta>/<variable>/<variable>_<estación>.csv; en las subcuencas también sub1 o 1 en vez de sub01. None si no existe."""
    nombres = [estacion]
    if estacion.startswith('sub') and estacion[3:].isdigit():
        n = int(estacion[3:])
        nombres += [f'sub{n}', f'{n:02d}', str(n)]
    for e in nombres:
        for r in (os.path.join(carpeta, f'{variable}_{e}.csv'), os.path.join(carpeta, variable, f'{e}.csv'),
                  os.path.join(carpeta, variable, f'{variable}_{e}.csv')):
            if os.path.exists(r):
                return r
    return None


def leer_clima_proyectado(carpeta, modelo_zip):
    """Lee los CSV de un escenario: <carpeta>/<variable>_<estación>.csv o <carpeta>/<variable>/<estación>.csv, con la fecha en la primera columna y el valor en la segunda.
    Devuelve (clima, resumen): clima = {variable: DataFrame fecha x estación} y resumen = tabla de revisión por variable.
    Falla con un mensaje claro si falta algún archivo, si las fechas no son años completos y diarios o si las fechas difieren entre series."""
    est = nombres_estaciones(modelo_zip)
    esperados = {v: (est['pcp'] if v == 'pcp' else est['sub']) for v in VARIABLES_CLIMA}
    rutas, faltan = {}, []
    for v, nombres in esperados.items():
        for e in nombres:
            r = _ruta_csv_clima(carpeta, v, e)
            if r is None:
                faltan.append(f'{v}_{e}.csv')
            else:
                rutas[(v, e)] = r
    if faltan:
        sub = sorted(d for d in os.listdir(carpeta) if os.path.isdir(os.path.join(carpeta, d))) if os.path.isdir(carpeta) else []
        raise FileNotFoundError(f'En {carpeta} faltan {len(faltan)} archivos, por ejemplo: {faltan[:5]}. '
                                f'Se aceptan <variable>_<estación>.csv o <variable>/<estación>.csv. Subcarpetas encontradas: {sub}')
    clima, filas = {}, []
    for v, nombres in esperados.items():
        cols = {e: pd.read_csv(rutas[(v, e)], usecols=[0, 1], index_col=0, parse_dates=True).iloc[:, 0]
                for e in nombres}
        df = pd.DataFrame(cols)
        df.index = pd.DatetimeIndex(df.index).normalize()
        clima[v] = df.sort_index()
    ref = clima['pcp'].index
    for v, df in clima.items():
        if not df.index.equals(ref):
            raise ValueError(f'Las fechas de {v} no coinciden con las de pcp en {carpeta}.')
    esperadas = pd.date_range(ref[0], ref[-1], freq='D')
    if len(esperadas) != len(ref) or ref.duplicated().any():
        faltan_d = esperadas.difference(ref)
        raise ValueError(f'Las fechas no son diarias y continuas en {carpeta}: faltan {len(faltan_d)} días '
                         f'(primeros: {[str(d.date()) for d in faltan_d[:5]]}). Revisar el calendario (29 de febrero).')
    if not (ref[0].month == 1 and ref[0].day == 1 and ref[-1].month == 12 and ref[-1].day == 31):
        raise ValueError(f'El periodo debe empezar el 1 de enero y terminar el 31 de diciembre ({ref[0].date()} a {ref[-1].date()}).')
    for v, df in clima.items():
        lo, hi = RANGOS_CLIMA[v]
        fuera = int(((df < lo) | (df > hi)).sum().sum())
        filas.append({'variable': v, 'unidad': UNIDADES_CLIMA[v], 'estaciones': df.shape[1], 'inicio': str(ref[0].date()),
                      'fin': str(ref[-1].date()), 'dias': len(ref), 'pct_vacios': round(100 * df.isna().mean().mean(), 3),
                      'min': round(float(np.nanmin(df.values)), 3), 'media': round(float(np.nanmean(df.values)), 3),
                      'max': round(float(np.nanmax(df.values)), 3), 'valores_fuera_de_rango': fuera,
                      'rango_esperado': f'{lo} a {hi}'})
    resumen = pd.DataFrame(filas)
    inv = int((clima['tmax'].values < clima['tmin'].values).sum())
    resumen.attrs['tmax_menor_que_tmin'] = inv
    return clima, resumen


def _linea_clima(fecha, valores, ancho, dec):
    campos = ''.join(f'{(-99.0 if not np.isfinite(v) else v):0{ancho}.{dec}f}' for v in valores)
    return f'{fecha.year:4d}{fecha.dayofyear:03d}{campos}'


def _editar_cio(texto, anio_ini, nbyr, idaf, idal, nyskip):
    nuevos = {'NBYR': nbyr, 'IYR': anio_ini, 'IDAF': idaf, 'IDAL': idal, 'NYSKIP': nyskip}
    lineas = texto.splitlines()
    for i, l in enumerate(lineas):
        for k, v in nuevos.items():
            if re.match(rf'^\s*-?\d+\s*\|\s*{k}\b', l):
                lineas[i] = f'{v:16d}' + l[l.index('|') - 4:] if l.index('|') >= 4 else f'{v:16d}    ' + l[l.index('|'):]
    return '\n'.join(lineas) + '\n'


def construir_zip_escenario(zip_base, clima, zip_destino, anios_calentamiento):
    """Copia el modelo zip_base cambiando solo el periodo (file.cio) y los archivos de clima (los del escenario).
    clima: {variable: DataFrame fecha x estación} de leer_clima_proyectado, con las mismas estaciones y orden del modelo."""
    ref = clima['pcp'].index
    nbyr, idaf, idal = ref[-1].year - ref[0].year + 1, ref[0].dayofyear, ref[-1].dayofyear
    nuevos = {}
    originales = {k: _texto_zip(zip_base, FORMATO_CLIMA[k][0]).splitlines() for k in FORMATO_CLIMA}
    cabeceras = {'pcp': 4, 'tmp': 4, 'solar': 1, 'humedad': 1, 'viento': 1}
    for k, (archivo, ancho, dec) in FORMATO_CLIMA.items():
        if k == 'tmp':
            filas = [np.column_stack([clima['tmax'].values[i], clima['tmin'].values[i]]).ravel() for i in range(len(ref))]
        else:
            filas = list(clima[k].values)
        cuerpo = [_linea_clima(f, v, ancho, dec) for f, v in zip(ref, filas)]
        nuevos[archivo.lower()] = '\n'.join(originales[k][:cabeceras[k]] + cuerpo) + '\n'
    os.makedirs(os.path.dirname(os.path.abspath(zip_destino)), exist_ok=True)
    with zipfile.ZipFile(zip_base) as zin, zipfile.ZipFile(zip_destino, 'w', zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            base = item.filename.lower().split('/')[-1]
            if base == 'file.cio':
                zout.writestr(item.filename, _editar_cio(zin.read(item.filename).decode('latin-1'), ref[0].year, nbyr, idaf, idal,
                                                         anios_calentamiento).encode('latin-1'))
            elif base in nuevos:
                zout.writestr(item.filename, nuevos[base].encode('latin-1'))
            else:
                zout.writestr(item.filename, zin.read(item.filename))
    return zip_destino


# ---------- zonas de ET y red de subcuencas ----------
def topologia(modelo_zip):
    """Lee fig.fig. Devuelve (U, saveconc): U[sub] = subcuencas aguas arriba de la salida de esa subcuenca (incluida ella);
    saveconc = {archivo: subcuencas aguas arriba de ese punto}."""
    with zipfile.ZipFile(modelo_zip) as z:
        fig = z.read([n for n in z.namelist() if n.lower().endswith('fig.fig')][0]).decode(errors='ignore').splitlines()
    loc, U, saveconc = {}, {}, {}
    for i, l in enumerate(fig):
        t = l.split()
        if not t:
            continue
        if t[0] == 'subbasin':
            loc[int(t[2])] = {int(t[3])}
        elif t[0] == 'route':
            loc[int(t[2])] = set(loc.get(int(t[4]), set())); U[int(t[3])] = set(loc[int(t[2])])
        elif t[0] == 'add':
            loc[int(t[2])] = set(loc.get(int(t[3]), set())) | set(loc.get(int(t[4]), set()))
        elif t[0] == 'saveconc':
            saveconc[fig[i + 1].strip()] = set(loc.get(int(t[2]), set()))
    return U, saveconc


def zonas_desde_modelo(modelo_zip, definicion, estaciones):
    """{zona: [subcuencas]}. definicion[zona] puede traer 'aguas_arriba' (estación), 'menos' (estación cuya cuenca se resta)
    o 'subcuencas' (lista). estaciones = C.ESTACIONES (estación -> archivo saveconc)."""
    _, saveconc = topologia(modelo_zip)
    zonas = {}
    for nombre, d in definicion.items():
        if 'subcuencas' in d:
            s = set(d['subcuencas'])
        else:
            s = set(saveconc[estaciones[d['aguas_arriba']]])
            if 'menos' in d:
                s -= set(saveconc[estaciones[d['menos']]])
        zonas[nombre] = sorted(s)
    return zonas


# ---------- correr SWAT: caudal en las estaciones y ET, lluvia por zona ----------
def leer_output_sub_multi(ruta, ini_fecha, columnas):
    """Como leer_output_sub, pero lee varias columnas de output.sub en una pasada. Devuelve ({columna: DataFrame fecha x subcuenca}, área)."""
    with open(ruta) as f:
        lineas = f.read().splitlines()
    i_cab = next(i for i, l in enumerate(lineas) if 'AREAkm2' in l)
    cab = lineas[i_cab].split()[4:]
    faltan = [c for c in columnas if c not in cab]
    if faltan:
        raise ValueError(f'{faltan} no están en output.sub. Columnas impresas: {cab}')
    js = [cab.index(c) for c in columnas]
    subs, dias, areas, vals = [], [], [], []
    for l in lineas[i_cab + 1:]:
        t = l.split()
        if len(t) < 5:
            continue
        m = re.match(r'^(\d+)(\.\d+E[+-]\d+)$', t[3])
        if m is None:
            raise ValueError(f'No pude separar día y área en: {l[:80]}')
        subs.append(int(t[1])); dias.append(int(m.group(1))); areas.append(float('0' + m.group(2)))
        vals.append([float(t[4 + j]) for j in js])
    subs, dias, vals = np.array(subs), np.array(dias), np.array(vals)
    nsub = int(subs.max())
    npasos = len(subs) // nsub
    fechas = pd.date_range(pd.Timestamp(ini_fecha), periods=npasos, freq='D')
    if len(subs) % nsub or not np.array_equal(dias, np.repeat(fechas.dayofyear.values, nsub)):
        raise ValueError('El día juliano impreso no coincide con el calendario reconstruido (revisar IYR + NYSKIP e IPRINT = 1).')
    area = pd.DataFrame(np.array(areas).reshape(npasos, nsub), index=fechas, columns=range(1, nsub + 1))
    out = {c: pd.DataFrame(vals[:, k].reshape(npasos, nsub), index=fechas, columns=range(1, nsub + 1)) for k, c in enumerate(columnas)}
    return out, area


def correr_modelo_zonas(cfg, modelo_zip, params, archivos, zonas):
    """Corre SWAT una vez. Devuelve {'Q': {archivo: Serie de caudal m3/s}, 'ET': DataFrame fecha x zona (mm/día),
    'P': DataFrame fecha x zona (mm/día)}. La ET y la lluvia de cada zona son el promedio ponderado por área de sus subcuencas."""
    m = swat_config.ModelSetup(modelo_zip)
    m.swat_dir = cfg.swat_dir; m.temp_dir = cfg.temp_run_dir; m.output_dir = cfg.temp_dir
    m.verbose = cfg.verbose; m.swat_exec_name = cfg.swat_exec_name; m.param = params
    cfg.lock.acquire()
    m.new_model_name = 'RUN{:04d}'.format(cfg.runid.get_id())
    m.prepare_swat()
    cfg.lock.release()
    try:
        m.run_swat()
        m.read_output()
        q = {}
        for a in archivos:
            m.simulated(a, plot=False)
            q[a] = m.sim_ts[cfg.out_var].copy()
        ini, _ = inicio_salida(modelo_zip)
        v, area = leer_output_sub_multi(os.path.join(m.run_output_dir, 'output.sub'), ini, ['ETmm', 'PRECIPmm'])
    finally:
        m.remove_swat()
    et = pd.DataFrame({z: media_ponderada_por_area(v['ETmm'][s], area[s]) for z, s in zonas.items()})
    p = pd.DataFrame({z: media_ponderada_por_area(v['PRECIPmm'][s], area[s]) for z, s in zonas.items()})
    return {'Q': q, 'ET': et, 'P': p}


def correr_ensemble_zonas(cfg, modelo_zip, sites, zonas, X, miembros, n_hilos):
    """Corre SWAT una vez por cada fila de X. Devuelve {'Q_<estación>': DataFrame fecha x miembros (m3/s),
    'ET_<zona>': DataFrame fecha x miembros (mm/día), 'P_<zona>': DataFrame fecha x una columna 'unico' (mm/día)}.
    La lluvia no depende de los parámetros, por eso se guarda una sola columna."""
    archivos = [a for a, _ in sites.values()]

    def una(x):
        try:
            return correr_modelo_zonas(cfg, modelo_zip, param_desde_x(cfg, x), archivos, zonas)
        except Exception as e:
            return e

    with ThreadPool(n_hilos) as pool:
        res = pool.map(una, list(X))
    for j, r in enumerate(res):
        if isinstance(r, Exception):
            print(f'{miembros[j]} falló en paralelo ({type(r).__name__}: {str(r)[:80]}); se repite solo...')
            res[j] = correr_modelo_zonas(cfg, modelo_zip, param_desde_x(cfg, X[j]), archivos, zonas)
    out = {}
    for n, (a, _) in sites.items():
        out[f'Q_{n}'] = pd.concat([como_serie(r['Q'][a]) for r in res], axis=1, keys=miembros)
    for z in zonas:
        out[f'ET_{z}'] = pd.concat([r['ET'][z] for r in res], axis=1, keys=miembros)
        out[f'P_{z}'] = res[0]['P'][[z]].rename(columns={z: 'unico'})
    return out


def clima_por_zona(clima, zonas, areas):
    """Temperatura máxima y mínima media de cada zona, ponderada por el área de sus subcuencas.
    clima: {variable: DataFrame fecha x estación}; areas: {subcuenca: km2}. Devuelve {'Tmax_<zona>': DataFrame con columna 'unico', 'Tmin_<zona>': ...}."""
    out = {}
    for z, subs in zonas.items():
        w = np.array([areas[s] for s in subs]); w = w / w.sum()
        for v, pref in (('tmax', 'Tmax'), ('tmin', 'Tmin')):
            serie = (clima[v].iloc[:, [s - 1 for s in subs]] * w).sum(axis=1, min_count=1)
            out[f'{pref}_{z}'] = serie.to_frame('unico')
    return out


def unir_periodos(a, b):
    """Junta, serie por serie, dos diccionarios de resultados de periodos consecutivos (calibración y validación)."""
    return {k: pd.concat([a[k], b[k]]).sort_index() for k in a}


def guardar_series(series, carpeta, prefijo):
    os.makedirs(carpeta, exist_ok=True)
    for nombre, df in series.items():
        d = df.copy(); d.index.name = 'fecha'
        d.to_csv(os.path.join(carpeta, f'{prefijo}_{nombre}.csv'))


def cargar_series(carpeta, prefijo):
    """Lee los CSV <prefijo>_<serie>.csv de carpeta. Devuelve {serie: DataFrame} o {} si no hay ninguno."""
    out = {}
    if not os.path.isdir(carpeta):
        return out
    for f in sorted(os.listdir(carpeta)):
        if f.startswith(prefijo + '_') and f.endswith('.csv'):
            out[f[len(prefijo) + 1:-4]] = pd.read_csv(os.path.join(carpeta, f), index_col=0, parse_dates=True)
    return out


# ---------- agregación, cambios y rango histórico ----------
def tipo_serie(nombre):
    return nombre.split('_')[0]


def agregar(df, nombre, paso):
    """Agrega una serie diaria: paso 'A' (año; el índice queda como año) o 'M' (mes). Q y temperatura promedian; ET y lluvia suman."""
    r = df.resample('YS' if paso == 'A' else 'MS')
    out = getattr(r, AGREGACION[tipo_serie(nombre)])()
    if paso == 'A':
        out.index = out.index.year
    return out


def climatologia_mensual(df, nombre):
    """Promedio, entre años, del valor mensual de cada mes del año (12 filas x columnas)."""
    m = agregar(df, nombre, 'M')
    return m.groupby(m.index.month).mean()


def recortar_anios(df, a, b):
    return df[(df.index.year >= a) & (df.index.year <= b)]


def tabla_cambios(hist, fut, periodos, banda, escenario):
    """Cambio de cada serie entre el periodo base (hist) y cada periodo futuro, por miembro del frente.
    hist, fut: {serie: DataFrame diario}; periodos: {nombre: (año inicial, año final)}.
    Q, ET y lluvia: cambio en %. Temperatura: cambio en °C. Devuelve una fila por serie y periodo con la mediana y la banda entre miembros."""
    filas = []
    for nombre, h in hist.items():
        tipo = tipo_serie(nombre)
        base = agregar(h, nombre, 'A').mean()
        for per, (a, b) in periodos.items():
            f = recortar_anios(fut[nombre], a, b)
            if f.empty:
                continue
            fmean = agregar(f, nombre, 'A').mean()
            if tipo in ('Tmax', 'Tmin'):
                cambio, unidad = fmean - base, '°C'
            else:
                cambio, unidad = 100 * (fmean / base - 1), '%'
            filas.append({'escenario': escenario, 'serie': nombre, 'periodo': per, 'unidad_cambio': unidad,
                          'base_mediana': float(np.median(base)), 'futuro_mediana': float(np.median(fmean)),
                          'cambio_mediana': float(np.median(cambio)),
                          'cambio_inf': float(np.percentile(cambio, banda[0])), 'cambio_sup': float(np.percentile(cambio, banda[1]))})
    return pd.DataFrame(filas)


def comparar_con_rango(hist, fut, escenario, nombres=None):
    """Marca los años y los meses proyectados que quedan fuera del rango (mínimo a máximo) del periodo base.
    nombres: series a revisar (por defecto todas las de hist). Con varios miembros se usa la mediana del ensemble. Devuelve (resumen, anual, mensual):
    resumen = una fila por serie con el % de años y de meses fuera; anual y mensual = {serie: DataFrame con valor, mínimo, máximo, estado}."""
    filas, anual, mensual = [], {}, {}
    for nombre in (nombres or list(hist)):
        h = hist[nombre]
        ha = agregar(h, nombre, 'A').median(axis=1)
        fa = agregar(fut[nombre], nombre, 'A').median(axis=1)
        lo, hi = ha.min(), ha.max()
        ea = pd.Series(np.where(fa > hi, 'sobre', np.where(fa < lo, 'bajo', 'dentro')), index=fa.index)
        anual[nombre] = pd.DataFrame({'valor': fa, 'minimo_base': lo, 'maximo_base': hi, 'estado': ea})
        hm = agregar(h, nombre, 'M').median(axis=1)
        fm = agregar(fut[nombre], nombre, 'M').median(axis=1)
        lim = hm.groupby(hm.index.month).agg(['min', 'max'])
        lo_m, hi_m = lim.loc[fm.index.month, 'min'].values, lim.loc[fm.index.month, 'max'].values
        em = pd.Series(np.where(fm.values > hi_m, 'sobre', np.where(fm.values < lo_m, 'bajo', 'dentro')), index=fm.index)
        mensual[nombre] = pd.DataFrame({'valor': fm, 'minimo_base': lo_m, 'maximo_base': hi_m, 'estado': em})
        filas.append({'escenario': escenario, 'serie': nombre, 'anios_fuera_pct': round(100 * (ea != 'dentro').mean(), 1),
                      'anios_sobre': int((ea == 'sobre').sum()), 'anios_bajo': int((ea == 'bajo').sum()),
                      'primer_anio_fuera': int(ea[ea != 'dentro'].index[0]) if (ea != 'dentro').any() else None,
                      'meses_fuera_pct': round(100 * (em != 'dentro').mean(), 1)})
    resumen = pd.DataFrame(filas)
    resumen['primer_anio_fuera'] = resumen['primer_anio_fuera'].astype('Int64')
    return resumen, anual, mensual


# ---------- mapa de los puntos de ET ----------
def leer_shp_poligonos(ruta):
    """Lee un .shp de polígonos sin otras librerías. Devuelve una lista (un elemento por polígono) de listas de anillos (arrays n x 2)."""
    import struct
    b = open(ruta, 'rb').read()
    if struct.unpack('<i', b[32:36])[0] != 5:
        raise ValueError('El shapefile no es de polígonos.')
    pos, polys = 100, []
    while pos < len(b):
        cl = struct.unpack('>i', b[pos + 4:pos + 8])[0]
        rec = b[pos + 8:pos + 8 + cl * 2]
        pos += 8 + cl * 2
        npart, npts = struct.unpack('<ii', rec[36:44])
        partes = list(struct.unpack('<%di' % npart, rec[44:44 + 4 * npart])) + [npts]
        o = 44 + 4 * npart
        pts = np.frombuffer(rec[o:o + 16 * npts], dtype='<f8').reshape(-1, 2)
        polys.append([pts[partes[i]:partes[i + 1]] for i in range(npart)])
    return polys


def area_poligono_km2(anillos):
    a = 0.0
    for r in anillos:
        x, y = r[:, 0], r[:, 1]
        a += 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return abs(a) / 1e6


def emparejar_poligonos(polys, modelo_zip, tol_km2=0.05):
    """El shapefile no trae atributos: cada polígono se asigna a la subcuenca del modelo con la misma área (SUB_KM de los .sub).
    Devuelve {subcuenca: índice del polígono}. Falla si algún área difiere más de tol_km2."""
    from scipy.optimize import linear_sum_assignment
    datos = _datos_subcuencas(modelo_zip)
    subs = sorted(datos)
    a_poly = np.array([area_poligono_km2(p) for p in polys])
    a_sub = np.array([datos[s][0] for s in subs])
    if len(a_poly) != len(a_sub):
        raise ValueError(f'El shapefile tiene {len(a_poly)} polígonos y el modelo {len(a_sub)} subcuencas.')
    r, c = linear_sum_assignment(np.abs(a_poly[:, None] - a_sub[None, :]))
    asg = {subs[j]: int(i) for i, j in zip(r, c)}
    err = max(abs(a_poly[asg[s]] - datos[s][0]) for s in subs)
    if err > tol_km2:
        raise ValueError(f'No pude emparejar polígonos y subcuencas por área (error máximo {err:.2f} km2).')
    return asg


def _borde_exterior(polys, asg, subs):
    cnt = {}
    for s in subs:
        for r in polys[asg[s]]:
            q = np.round(r).astype(int)
            for a, b in zip(q[:-1], q[1:]):
                k = (tuple(a), tuple(b)) if tuple(a) < tuple(b) else (tuple(b), tuple(a))
                cnt[k] = cnt.get(k, 0) + 1
    return [[a, b] for (a, b), c in cnt.items() if c == 1]


def mapa_puntos_et(ruta_shp, modelo_zip, zonas, estaciones, ruta_png, particion='q27010'):
    """Mapa de las subcuencas (coordenadas del shapefile, en km) con los límites de cada zona de ET y la subcuenca donde sale cada
    estación de caudal. Color de relleno: aguas arriba de la estación `particion` o resto. Guarda PNG en ruta_png.
    Devuelve la tabla de subcuencas (número, área, elevación aproximada no incluida, zona)."""
    from matplotlib.patches import Polygon
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    polys = leer_shp_poligonos(ruta_shp)
    asg = emparejar_poligonos(polys, modelo_zip)
    U, saveconc = topologia(modelo_zip)
    datos = _datos_subcuencas(modelo_zip)
    aguas = saveconc[estaciones[particion]]
    fig, ax = plt.subplots(figsize=(8, 9))
    for s in sorted(datos):
        for r in polys[asg[s]]:
            ax.add_patch(Polygon(r / 1000, closed=True, facecolor='#9AA5B1' if s in aguas else '#E08E45',
                                 edgecolor='white', lw=0.5, alpha=0.9))
    colores = ['black', '#2F4B66', '#C0392B', '#1E8449', '#7D3C98', '#B7950B', '#117A8B', '#6E2C00']
    estilos = ['-', '-', '--', '-', ':', '-', '-.', '-']
    ancho = [3.4, 1.6, 1.4, 1.4, 1.8, 2.2, 1.4, 1.4]
    handles = [Line2D([], [], marker='s', ls='', color='#9AA5B1', label=f'aguas arriba de {particion}'),
               Line2D([], [], marker='s', ls='', color='#E08E45', label='resto de la cuenca')]
    for k, (z, subs) in enumerate(zonas.items()):
        segs = [np.array(s) / 1000 for s in _borde_exterior(polys, asg, subs)]
        ax.add_collection(LineCollection(segs, colors=colores[k % 8], linewidths=ancho[k % 8], linestyles=estilos[k % 8], zorder=4 + k))
        handles.append(Line2D([], [], color=colores[k % 8], lw=ancho[k % 8], ls=estilos[k % 8], label=f'ET: {z} ({len(subs)} subcuenca' + ('' if len(subs) == 1 else 's') + ')'))
    cen = {}
    for s in datos:
        pts = np.vstack(polys[asg[s]]) / 1000
        cen[s] = pts.mean(axis=0)
        ax.text(*cen[s], str(s), fontsize=7, ha='center', va='center', color='#3b3b3b', zorder=20)
    for est, arch in estaciones.items():
        S = saveconc[arch]
        propia = [s for s in S if U.get(s) == S]
        if propia:
            ax.scatter(*cen[propia[0]], s=60, marker='D', color='#C0392B', edgecolor='white', zorder=30)
            ax.annotate(est, cen[propia[0]], xytext=(10, 8), textcoords='offset points', fontsize=8, color='#C0392B', zorder=31,
                        bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
    handles.append(Line2D([], [], marker='D', ls='', color='#C0392B', label='subcuenca donde sale una estación de caudal'))
    allp = np.vstack([np.vstack(polys[asg[s]]) for s in datos]) / 1000
    ax.set_xlim(allp[:, 0].min() - 3, allp[:, 0].max() + 3); ax.set_ylim(allp[:, 1].min() - 3, allp[:, 1].max() + 3)
    ax.set_aspect('equal')
    ax.set_xlabel('Este (km, EPSG:9377)'); ax.set_ylabel('Norte (km, EPSG:9377)')
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False, fontsize=8)
    ax.set_title('Zonas donde se calcula la evapotranspiración')
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=200, bbox_inches='tight')
    plt.show()
    filas = [{'subcuenca': s, 'area_km2': round(datos[s][0], 1), 'pluviometro': datos[s][1],
              'aguas_arriba_de_' + particion: s in aguas, **{f'zona_{z}': s in subs for z, subs in zonas.items()}} for s in sorted(datos)]
    return pd.DataFrame(filas)


def tabla_zonas(zonas, modelo_zip):
    """Una fila por zona: número de subcuencas, área y lista de subcuencas."""
    datos = _datos_subcuencas(modelo_zip)
    return pd.DataFrame([{'zona': z, 'n_subcuencas': len(s), 'area_km2': round(sum(datos[i][0] for i in s), 1),
                          'subcuencas': ' '.join(map(str, s))} for z, s in zonas.items()])


# ---------- gráficas de escenarios ----------
COLOR_ESC = {'hist': '#333333', 'ssp245': '#2E75B6', 'ssp585': '#C0392B'}


def _color(esc):
    return COLOR_ESC.get(esc, None)


def _banda_anual(df, nombre, banda):
    a = agregar(df, nombre, 'A')
    return a.median(axis=1), a.quantile(banda[0] / 100, axis=1), a.quantile(banda[1] / 100, axis=1)


def graficar_series_anuales(hist, futuros, nombres, banda, ruta, titulo, ncol=2):
    """Valor anual (mediana del ensemble y banda) del periodo base y de cada escenario, un panel por serie."""
    n = len(nombres); nf = -(-n // ncol)
    fig, axes = plt.subplots(nf, ncol, figsize=(6 * ncol, 3 * nf), squeeze=False, sharex=True)
    axes = axes.ravel()
    for ax, nombre in zip(axes, nombres):
        for esc, series in [('hist', hist)] + list(futuros.items()):
            m, lo, hi = _banda_anual(series[nombre], nombre, banda)
            ax.fill_between(m.index, lo, hi, color=_color(esc), alpha=0.2, lw=0)
            ax.plot(m.index, m, color=_color(esc), lw=1.4, label='referencia histórica' if esc == 'hist' else esc.upper())
        ax.set_title(nombre, fontsize=10)
        ax.set_ylabel(f'{UNIDAD_SERIE[tipo_serie(nombre)]} ({"promedio" if AGREGACION[tipo_serie(nombre)] == "mean" else "total"} anual)')
    for ax in axes[n:]:
        ax.axis('off')
    axes[0].legend(fontsize=8, loc='best')
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.show()


def graficar_ciclo_mensual(hist, futuros, nombres, banda, ruta, titulo, periodo, ncol=2):
    """Ciclo mensual medio (mediana del ensemble y banda) de la referencia histórica y de cada escenario en `periodo` (años)."""
    n = len(nombres); nf = -(-n // ncol)
    fig, axes = plt.subplots(nf, ncol, figsize=(6 * ncol, 3 * nf), squeeze=False)
    axes = axes.ravel()
    for ax, nombre in zip(axes, nombres):
        for esc, series in [('hist', hist)] + list(futuros.items()):
            d = series[nombre] if esc == 'hist' else recortar_anios(series[nombre], *periodo)
            c = climatologia_mensual(d, nombre)
            ax.fill_between(c.index, c.quantile(banda[0] / 100, axis=1), c.quantile(banda[1] / 100, axis=1), color=_color(esc), alpha=0.2, lw=0)
            ax.plot(c.index, c.median(axis=1), color=_color(esc), lw=1.4, label='referencia histórica' if esc == 'hist' else esc.upper())
        ax.set_xticks(range(1, 13)); ax.set_title(nombre, fontsize=10)
        ax.set_ylabel(f'{UNIDAD_SERIE[tipo_serie(nombre)]} (mensual)')
    for ax in axes[n:]:
        ax.axis('off')
    axes[0].legend(fontsize=8, loc='best')
    fig.suptitle(f'{titulo} | escenarios {periodo[0]}-{periodo[1]}')
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.show()


def graficar_cambios(tabla, series, periodo, ruta, titulo):
    """Cambio entre el periodo base y `periodo` para cada serie y escenario (mediana y banda entre miembros del frente)."""
    t = tabla[(tabla['periodo'] == periodo) & (tabla['serie'].isin(series))]
    esc = list(dict.fromkeys(t['escenario']))
    unidades = sorted(set(t['unidad_cambio']))
    fig, axes = plt.subplots(1, len(unidades), figsize=(max(5, 0.9 * len(series)) * len(unidades) + 1, 4), squeeze=False)
    for ax, u in zip(axes.ravel(), unidades):
        ts = t[t['unidad_cambio'] == u]
        nombres = [s for s in series if s in set(ts['serie'])]
        x = np.arange(len(nombres)); w = 0.8 / max(len(esc), 1)
        for k, e in enumerate(esc):
            d = ts[ts['escenario'] == e].set_index('serie').loc[nombres]
            ax.bar(x + (k - (len(esc) - 1) / 2) * w, d['cambio_mediana'], w, color=_color(e), label=e.upper(),
                   yerr=[d['cambio_mediana'] - d['cambio_inf'], d['cambio_sup'] - d['cambio_mediana']], capsize=2)
        ax.axhline(0, color='k', lw=0.6)
        ax.set_xticks(x); ax.set_xticklabels(nombres, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel(f'cambio ({u})')
    axes.ravel()[0].legend(fontsize=8)
    fig.suptitle(f'{titulo} | {periodo} frente a la referencia histórica')
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.show()


def graficar_rango(anual, escenario, nombres, ruta, ncol=2):
    """Valor anual proyectado frente al rango (mínimo a máximo) del periodo base; rojo = fuera del rango."""
    n = len(nombres); nf = -(-n // ncol)
    fig, axes = plt.subplots(nf, ncol, figsize=(6 * ncol, 2.8 * nf), squeeze=False)
    axes = axes.ravel()
    for ax, nombre in zip(axes, nombres):
        d = anual[nombre]
        ax.axhspan(d['minimo_base'].iloc[0], d['maximo_base'].iloc[0], color='#cccccc', alpha=0.6, label='rango del periodo base')
        ax.plot(d.index, d['valor'], color='#555555', lw=0.8)
        dentro, fuera = d[d['estado'] == 'dentro'], d[d['estado'] != 'dentro']
        ax.scatter(dentro.index, dentro['valor'], s=18, color='#2E75B6', label='dentro')
        ax.scatter(fuera.index, fuera['valor'], s=18, color='#C0392B', label='fuera')
        ax.set_title(f'{nombre} | {(d["estado"] != "dentro").mean() * 100:.0f} % de los años fuera', fontsize=10)
        ax.set_ylabel(UNIDAD_SERIE[tipo_serie(nombre)])
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    for ax in axes[n:]:
        ax.axis('off')
    axes[0].legend(fontsize=8, loc='best')
    fig.suptitle(f'Escenario {escenario.upper()}: años proyectados frente al rango del periodo base')
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.show()


def resumen_nivel(hist, futuros, nombres, banda, periodo):
    """Valor anual medio de cada serie en la referencia histórica y en cada escenario (años `periodo`):
    mediana entre miembros del frente y banda. Q y temperatura: promedio anual; ET y lluvia: total anual."""
    filas = []
    for n in nombres:
        fila = {'serie': n, 'unidad': UNIDAD_SERIE[tipo_serie(n)]}
        for esc, s in [('referencia', hist)] + list(futuros.items()):
            d = s[n] if esc == 'referencia' else recortar_anios(s[n], *periodo)
            v = agregar(d, n, 'A').mean()
            fila[f'{esc}_mediana'] = float(np.median(v))
            fila[f'{esc}_inf'] = float(np.percentile(v, banda[0]))
            fila[f'{esc}_sup'] = float(np.percentile(v, banda[1]))
        filas.append(fila)
    return pd.DataFrame(filas)


def graficar_duracion(hist, futuros, nombre, banda, ruta, periodo):
    """Curva de duración del caudal diario (probabilidad de excedencia, eje y logarítmico): mediana y banda entre miembros del frente."""
    p = np.linspace(0, 100, 201)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for esc, s in [('hist', hist)] + list(futuros.items()):
        d = s[nombre] if esc == 'hist' else recortar_anios(s[nombre], *periodo)
        curvas = np.array([np.percentile(d[c].dropna().values, 100 - p) for c in d.columns])
        ax.fill_between(p, np.percentile(curvas, banda[0], axis=0), np.percentile(curvas, banda[1], axis=0), color=_color(esc), alpha=0.2, lw=0)
        ax.plot(p, np.median(curvas, axis=0), color=_color(esc), lw=1.4, label='referencia histórica' if esc == 'hist' else esc.upper())
    ax.set_yscale('log'); ax.set_xlabel('probabilidad de excedencia (%)'); ax.set_ylabel('caudal diario (m³/s)')
    ax.set_title(f'{nombre}: curva de duración'); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.show()
