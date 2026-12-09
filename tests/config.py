# config.py
# Configuración compartida por los notebooks de calibración y validación.
# Los valores que cambian entre corridas se editan únicamente en este archivo.

CUENCA = 'Río La Vieja'
NOMBRE = 'Calibracion_Q_ET_relleno_filtrada_48_50_final'            # nombre de la corrida; las salidas se guardan en ../output/NOMBRE/

# Modelo y datos (rutas relativas a la carpeta de los notebooks)
ZIP_CAL = '../resources/Models/Cuenca_La_Vieja_Cal_clima_suelo_ok_pcp.zip'
ZIP_VAL = '../resources/Models/Cuenca_La_Vieja_Val_clima_suelo_ok_pcp.zip'
SWAT_EXEC = 'SWAT_Rev681'
DIR_TEMP = '~/swat_tmp'                   # carpeta temporal de las corridas de SWAT; debe estar en disco.
                                          # No usar /tmp si es tmpfs (memoria RAM): las salidas de SWAT pueden llenarla.
DIR_OBS = '../resources/Observed'         # observados completos: <estación>_cal.csv y <estación>_val.csv (los usa el notebook 0)
DIR_OBS_CAL = '../resources/Observed_filtrado'   # observados de calibración sin los años excluidos; los crea el Bloque 10 del notebook 0
ET_CSV = '../resources/Observed/ET_MODIS_40subcuencas.csv'

# estación : archivo exacto bajo saveconc en fig.fig
ESTACIONES = {
    'q27010': 'q27010.dat',
    'q27040': 'watout.dat',
    'q27090': 'q27090.dat',
    'q27100': 'q27100.dat',
}
# Peso de cada estación en el objetivo de caudal (se normalizan). Fijos, definidos antes de calibrar: la salida (q27040) pesa más
# porque integra toda la cuenca y tiene datos casi todos los días; q27010 pesa menos que la salida pero más que las pequeñas;
# q27090 y q27100 pesan poco porque cada una depende de un solo pluviómetro y su balance no cierra en ningún año.
PESOS = {'q27040': 2.0, 'q27010': 1.5, 'q27090': 0.5, 'q27100': 0.5}

# Años que no entran al objetivo de calibración, por estación (solo periodo de calibración; los datos no se borran, el notebook 1
# calcula sus métricas aparte). Decididos con el balance anual del notebook 0: en 2006, 2008 y 2009 la salida y las estaciones
# pequeñas no cierran (faltante >24 % de la lluvia, en el tramo entre q27010 y la salida); q27010 cierra en todos sus años.
ANIOS_EXCLUIDOS = {'q27040': [2006, 2008, 2009], 'q27010': [], 'q27090': [2006, 2008, 2009], 'q27100': [2006, 2008, 2009]}

# Optimización (UNSGA3)
N_HILOS = 12
MODO = 'prueba'                           # 'prueba' o 'final'
TAMANOS = {                               # (población, generaciones); la población debe ser múltiplo de N_HILOS
    'prueba': (12, 3),
    'final': (48, 50),                    # unas 3 h con 12 hilos (0.9 min por ola); se ajusta con el presupuesto del Bloque 7
}
SEMILLA = 1
PROBAR_ESCRITURA = False                  # True: verifica que cada parámetro se escribe en los archivos del modelo

# Validación
CORRER_CAL_EN_VALIDACION = True           # True: el ensemble también se ejecuta en el periodo de calibración
BANDA = (2.5, 97.5)                       # percentiles de la banda 95PPU

# Parámetros calibrados, según el análisis de sensibilidad.
# Formato: nombre : [[mínimo, máximo], método, archivo]
# CN2 y SOL_AWC se modifican como cambio relativo (multiply); los demás se reemplazan (replace).
# Quedan fijos, con el valor que ya tienen en el modelo: EPCO (1.0), BIOMIX (0.20) y CANMX (0 mm).
# REVAPMN: la guía solo exige un valor mayor o igual a 0; el tope de 1000 es el de swat-pytools.
# SURLAG: el valor base (2) proviene de la tabla de sensibilidad, porque el zip no incluye el archivo .bsn.
# CH_K2 queda fijo en 0 (valor del modelo): el río es perenne (no hay días con caudal 0 en las 4 estaciones).
# Los demás rangos son los de la guía del curso. Al terminar, revisar en los histogramas si algún parámetro queda
# pegado a un borde y reportarlo.
PARAMETROS = {
    'CN2':      [[-0.25, 0.25],   'multiply', 'mgt'],
    'SOL_AWC':  [[-0.25, 0.25],   'multiply', 'sol'],
    'ESCO':     [[0, 1],          'replace',  'hru'],
    'GWQMN':    [[0, 5000],       'replace',  'gw'],
    'GW_REVAP': [[0.02, 0.2],     'replace',  'gw'],
    'REVAPMN':  [[0, 1000],       'replace',  'gw'],
    'RCHRG_DP': [[0, 1],          'replace',  'gw'],
    'ALPHA_BF': [[0, 1],          'replace',  'gw'],
    'GW_DELAY': [[0, 500],        'replace',  'gw'],
    'SURLAG':   [[0.05, 24],      'replace',  'bsn'],
    'CH_N2':    [[0.01, 0.3],     'replace',  'rte'],
}


# ---------------------------------------------------------------------------------------------------------------
# Escenarios climáticos (notebook 3_escenarios.ipynb)
# ---------------------------------------------------------------------------------------------------------------
# Corrida de calibración de la que se toma el frente de Pareto. None: usa NOMBRE. Otro valor: el nombre de otra carpeta de ../output/
# (el frente se lee de ../output/<nombre>/calibracion/ y los resultados de escenarios se guardan en ../output/<nombre>/escenarios/).
CALIBRACION_ESCENARIOS = None
MAX_MIEMBROS = None                       # None: todas las soluciones del frente. Un número: solo las primeras (para probar).

# Clima proyectado: una carpeta por escenario dentro de DIR_CLIMA_PROY, con un CSV por variable y estación.
# Nombre del archivo: <variable>_<estación>.csv, con la variable en {pcp, tmax, tmin, solar, humedad, viento}.
#   pcp: 9 pluviómetros del modelo (p30180, p20150, ...), mm/día.
#   tmax, tmin (°C), solar (MJ/m²/día), humedad (fracción 0-1), viento (m/s): una serie por subcuenca (sub01 ... sub40).
# Columnas: fecha (AAAA-MM-DD) y valor; un día por fila, años completos (del 1 de enero al 31 de diciembre).
DIR_CLIMA_PROY = '../resources/Proyecciones'
ESCENARIOS = ['ssp245', 'ssp585']
ANIOS_CALENTAMIENTO = 2                   # primeros años de cada corrida de escenario que SWAT simula sin imprimir (llenar suelo y acuífero)
CO2 = 'fijo'                              # el CO2 del modelo (330 ppmv) no cambia entre escenarios: los cambios vienen solo del clima

# Referencia histórica: el mismo modelo con el clima observado (periodos de calibración y validación, con sus calentamientos).
PERIODO_BASE = (2002, 2018)
# Periodos futuros en los que se calculan los cambios (años inicial y final; se recortan a lo que haya después del calentamiento).
PERIODOS_CAMBIO = {'2027-2038': (2027, 2038), '2039-2050': (2039, 2050), '2027-2050': (2027, 2050)}
PERIODO_CICLO = (2027, 2050)              # años del escenario con los que se dibuja el ciclo mensual

# Zonas donde se promedia la ET (promedio ponderado por área de sus subcuencas).
#   aguas_arriba: cuenca aguas arriba de esa estación de caudal | menos: se resta la cuenca de otra estación | subcuencas: lista fija
ZONAS_ET = {
    'cuenca_completa':   {'aguas_arriba': 'q27040'},
    'cuenca_q27010':     {'aguas_arriba': 'q27010'},
    'tramo_final':       {'aguas_arriba': 'q27040', 'menos': 'q27010'},
    'cuenca_q27090':     {'aguas_arriba': 'q27090'},
    'cuenca_q27100':     {'aguas_arriba': 'q27100'},
    'subcuenca_alta_37': {'subcuencas': [37]},
}
SHP_SUBCUENCAS = '../resources/GIS/dem_rio_la_vieja_EPSG_9377wshed.shp'   # polígonos de las 40 subcuencas (para el mapa)
REUSAR_SERIES = True                      # True: si las series de una corrida ya están guardadas, las lee en vez de volver a correr SWAT
# Series con las que se revisa si el escenario sale del rango del periodo base (8f): lluvia y temperaturas de la cuenca, caudal en la salida y ET de la cuenca.
SERIES_RANGO = ['P_cuenca_completa', 'Tmax_cuenca_completa', 'Tmin_cuenca_completa', 'Q_q27040', 'ET_cuenca_completa']

# Tolerancia del balance (fraccion de la lluvia anual): piso de ruido de medicion, estimacion propia del proyecto.
# Caudal con +-10 % (supuesto de Kauffeldt et al. 2013, HESS 17, 2845) y ET de MODIS con +-150 mm/anio (diferencia entre
# productos de ET, Bouaziz et al. 2018, HESS 22, 6415) sobre ~2000 mm de lluvia y caudal cercano a la mitad de la lluvia
# dan ~5 % + ~7 % = ~12 %. No es un valor publicado: ajustarlo si se cambian esos supuestos.
TOL_BALANCE = 0.12
