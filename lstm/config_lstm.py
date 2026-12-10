# config_lstm.py
# Configuración de la exploración con red neuronal (LSTM) para el caudal de la salida (q27040).
# Rutas relativas a la carpeta lstm/. Los valores que cambian entre corridas se editan solo aquí.

CUENCA = 'Río La Vieja'

# Modelo SWAT del que se toman las entradas (el mismo de la calibración final, con el pluviómetro p20150 rellenado).
# Del zip de calibración salen el clima, las subcuencas y el periodo de entrenamiento; del de validación, el periodo de validación.
ZIP_CAL = '../resources/Models/Cuenca_La_Vieja_Cal_clima_suelo_ok_pcp.zip'
ZIP_VAL = '../resources/Models/Cuenca_La_Vieja_Val_clima_suelo_ok_pcp.zip'

# Estación objetivo: archivo saveconc de fig.fig (define las subcuencas aguas arriba) y caudal observado (año, día juliano, m3/s).
ESTACION = 'q27040'
ARCHIVO_SAVECONC = 'watout.dat'
Q_OBS_CAL = '../resources/Observed/q27040_cal.csv'
Q_OBS_VAL = '../resources/Observed/q27040_val.csv'

# ET de MODIS por subcuenca (el mismo CSV de la calibración de SWAT): Subbasin, fecha (inicio de la ventana), ET_mm (suma de la ventana).
# Ventanas de 8 días desde el 1 de enero; la última del año llega al 31 de diciembre (5 o 6 días).
ET_CSV = '../resources/Observed/ET_MODIS_40subcuencas.csv'

# Variables de entrada, en este orden (columnas de la tabla y tercera dimensión de las ventanas).
# P: lluvia ponderada por área usando el pluviómetro asignado a cada subcuenca (la misma que recibe SWAT).
# Las demás: promedio ponderado por área de las 40 series por subcuenca del modelo.
VARIABLES = ['P_mm', 'Tmax_C', 'Tmin_C', 'Rad_MJm2', 'HR_frac', 'Viento_ms']
# Objetivos (salidas de la red), en este orden:
#   Q_mm:  caudal de q27040 en lámina equivalente (mm/día) sobre el área aguas arriba
#   ET_mm: ET de MODIS promediada por área sobre la misma cuenca, en mm/día (suma de la ventana / días de la ventana)
# Una muestra entra solo si tiene los dos objetivos (la ET está completa; los días sin caudal se descartan).
OBJETIVOS = ['Q_mm', 'ET_mm']

# Periodos: se leen del file.cio de cada zip (IYR, NBYR, NYSKIP).
#   entrenamiento = todos los años del zip de calibración (calentamiento + calibración de SWAT)
#   validación    = años impresos del zip de validación (sin su calentamiento)
# Las estadísticas de normalización salen solo del periodo de entrenamiento.

# Ventanas de entrada candidatas (días); se eligen en la fase A con el criterio de la validación interna.
N_CANDIDATOS = [30, 60, 90, 180, 365]

# Salidas del notebook 1
DIR_SALIDA = '../output/LSTM/datos_entrada'


# ---------------------------------------------------------------------------------------------------------------
# Red y entrenamiento (notebook 2_red_lstm.ipynb). Arquitectura y batch de Kratzert et al. (2018), HESS 22, 6005.
# ---------------------------------------------------------------------------------------------------------------
UNIDADES = 20                  # unidades por capa LSTM (largo de h y c)
CAPAS = 2                      # capas LSTM apiladas
DROPOUT = 0.10                 # entre las dos capas LSTM, como en el artículo
TASA_APRENDIZAJE = 1e-3        # Adam (el artículo no indica el optimizador; Adam 1e-3 es el usado después en NeuralHydrology)
BATCH = 512
SEMILLA = 1                    # una sola semilla, como el artículo
W_ET = 1.0                     # pérdida = MSE(Q) + W_ET * MSE(ET), ambos objetivos normalizados
DISPOSITIVO = 'auto'           # 'auto' (GPU si hay), 'cpu' o 'cuda'

# Fase A: corrida preliminar para elegir N y número de épocas (como Kratzert eligió sus 50 épocas)
VAL_INTERNA = ('2010-01-01', '2010-12-31')   # se reserva del entrenamiento; la fase A entrena con los días anteriores
EPOCAS_MAX = 200
PACIENCIA = None               # None: siempre 200 épocas. Un número: corta una N si el criterio no mejora en esas épocas (solo ahorra tiempo)
# Criterio = promedio de KGE del caudal (diario) y KGE de la ET (sumas por ventana de MODIS), en la validación interna.

# Salidas del notebook 2
DIR_RED = '../output/LSTM/red'
REUSAR = True                  # True: si la fase A o el modelo final ya están guardados en DIR_RED, los lee en vez de volver a entrenar


# ---------------------------------------------------------------------------------------------------------------
# Balance anual y comparación con SWAT (notebook 2)
# ---------------------------------------------------------------------------------------------------------------
# Series guardadas por el notebook de validación de SWAT (2_validacion.ipynb) de la calibración final con UNSGA3:
# caudal diario de q27040 (m3/s) y ET de la cuenca por ventana de 8 días (mm), con el observado y una columna por miembro del frente.
CALIBRACION_SWAT = '../output/Calibracion_Q_ET_relleno_filtrada_48_50_final'
# faltante = (Q + ET) - P en mm/año; positivo = sale más agua de la que entra. Cierra si |faltante| <= TOL_BALANCE * P
# (la misma tolerancia de tests/config.py).
TOL_BALANCE = 0.12
MIN_DIAS_Q = 300               # un año entra al balance si tiene al menos estos días con caudal observado
ANIOS_MARCADOS = [2006, 2008, 2009]   # años que SWAT excluyó de la calibración por balance
