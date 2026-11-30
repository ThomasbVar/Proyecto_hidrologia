# config.py
# Configuración compartida por los notebooks de calibración y validación.
# Lo único que se edita entre corridas está en este archivo.

CUENCA = 'Río La Vieja'
NOMBRE = 'Calibracion_Q_ET_1'            # nombre de la corrida; las salidas van a ../output/NOMBRE/

# ---- modelo y datos (rutas relativas a la carpeta de los notebooks) ----
ZIP_CAL = '../resources/Models/Cuenca_La_Vieja_Cal.zip'
ZIP_VAL = '../resources/Models/Cuenca_La_Vieja_Val.zip'
SWAT_EXEC = 'SWAT_Rev681'
DIR_OBS = '../resources/Observed'         # busca <estación>_cal.csv y <estación>_val.csv
ET_CSV = '../resources/Observed/ET_MODIS_40subcuencas.csv'

# estación : archivo EXACTO bajo saveconc en fig.fig
ESTACIONES = {
    'q27010': 'q27010.dat',
    'q27040': 'watout.dat',
    'q27090': 'q27090.dat',
    'q27100': 'q27100.dat',
}
PESOS = {'q27040': 2}                     # peso de cada estación en el objetivo de caudal; el resto pesa 1

# ---- optimización (UNSGA3) ----
N_HILOS = 12
MODO = 'prueba'                           # 'prueba' o 'final'
TAMANOS = {                               # (población, generaciones); la población debe ser múltiplo de N_HILOS
    'prueba': (12, 3),
    'final': (96, 50),                    # valores de referencia: ajustar con el presupuesto del Bloque 7
}
SEMILLA = 1
PROBAR_ESCRITURA = False                  # True una vez: comprueba que se escriben todos los parámetros

# ---- validación ----
CORRER_CAL_EN_VALIDACION = True           # True: el ensemble también se corre en el periodo de calibración
BANDA = (2.5, 97.5)                       # percentiles de la banda 95PPU

# ---- parámetros calibrados: nombre : [[mín, máx], método, archivo] ----
PARAMETROS = {
    'BIOMIX':   [[0, 1],          'replace',  'mgt'],
    'CN2':      [[-0.25, 0.25],   'multiply', 'mgt'],
    'CANMX':    [[0, 100],        'replace',  'hru'],
    'ESCO':     [[0, 1],          'replace',  'hru'],
    'EPCO':     [[0, 1],          'replace',  'hru'],
    'GW_DELAY': [[0, 500],        'replace',  'gw'],
    'ALPHA_BF': [[0, 1],          'replace',  'gw'],
    'GWQMN':    [[0, 5000],       'replace',  'gw'],
    'GW_REVAP': [[0.02, 0.2],     'replace',  'gw'],
    'REVAPMN':  [[0, 1000],       'replace',  'gw'],
    'RCHRG_DP': [[0, 1],          'replace',  'gw'],
    'CH_N2':    [[0, 0.3],        'replace',  'rte'],
    'CH_K2':    [[0, 500],        'replace',  'rte'],
    'SOL_AWC':  [[-0.25, 0.25],   'multiply', 'sol'],
    'SURLAG':   [[1, 24],         'replace',  'bsn'],
}
