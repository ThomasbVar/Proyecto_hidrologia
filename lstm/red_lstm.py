# red_lstm.py
# Red LSTM y entrenamiento (PyTorch). Arquitectura de Kratzert et al. (2018), HESS 22, 6005: dos capas LSTM de 20 unidades,
# dropout de 10 % entre capas y una capa densa que toma el estado oculto del último día de la ventana (secuencia a uno).
# Aquí la capa densa tiene dos salidas: caudal y ET (normalizados).

import copy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

import funciones_lstm as fl


class RedLSTM(nn.Module):
    """x (batch, N, k) -> LSTM de `capas` capas con `unidades` unidades (dropout entre capas) -> h del último día -> densa -> (batch, m)."""

    def __init__(self, n_entradas, n_salidas, unidades=20, capas=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_entradas, hidden_size=unidades, num_layers=capas,
                            dropout=dropout if capas > 1 else 0.0, batch_first=True)
        self.densa = nn.Linear(unidades, n_salidas)

    def forward(self, x):
        salida, _ = self.lstm(x)              # (batch, N, unidades): h de la última capa en cada día; h y c parten de cero en cada ventana
        return self.densa(salida[:, -1, :])   # solo el último día de la ventana


def elegir_dispositivo(opcion='auto'):
    if opcion == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(opcion)


def fijar_semilla(semilla):
    """Misma inicialización de pesos y mismo orden de batches en cada corrida."""
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)


def crear_red(cfg, n_entradas, n_salidas, dispositivo):
    return RedLSTM(n_entradas, n_salidas, cfg.UNIDADES, cfg.CAPAS, cfg.DROPOUT).to(dispositivo)


def perdida(pred, y, w_et):
    """MSE(Q) + w_et * MSE(ET), sobre objetivos normalizados (columna 0 = Q, columna 1 = ET)."""
    return ((pred[:, 0] - y[:, 0]) ** 2).mean() + w_et * ((pred[:, 1] - y[:, 1]) ** 2).mean()


def una_epoca(red, opt, X, y, batch, w_et, generador, dispositivo):
    """Recorre todas las muestras una vez, barajadas, en batches; un paso de Adam por batch.
    Devuelve la pérdida media de la época (ponderada por el tamaño de cada batch)."""
    red.train()
    orden = torch.randperm(len(X), generator=generador)
    total = 0.0
    for i in range(0, len(X), batch):
        idx = orden[i:i + batch]
        xb, yb = X[idx].to(dispositivo), y[idx].to(dispositivo)
        opt.zero_grad()
        l = perdida(red(xb), yb, w_et)
        l.backward()
        opt.step()
        total += l.item() * len(idx)
    return total / len(X)


@torch.no_grad()
def predecir(red, X, dispositivo, lote=2048):
    """Predicción en modo evaluación (sin dropout), en lotes. X: array (n, N, k). Devuelve array (n, m) normalizado."""
    red.eval()
    salidas = [red(torch.from_numpy(X[i:i + lote]).to(dispositivo)).cpu().numpy() for i in range(0, len(X), lote)]
    return np.concatenate(salidas) if salidas else np.zeros((0, 2), dtype=np.float32)


def predecir_dias(red, tabla_norm, variables, objetivos, estad, N, inicio, fin, dispositivo):
    """Predice todos los días entre inicio y fin que tengan su ventana de N días de clima completa (tengan o no observado).
    Devuelve un DataFrame diario con los objetivos en mm/día (desnormalizados con estad)."""
    X, _, f = fl.crear_ventanas(tabla_norm, variables, objetivos, N, inicio, fin, exigir_objetivos=False)
    z = predecir(red, X, dispositivo)
    return pd.DataFrame({o: fl.desnormalizar(z[:, j], estad[o]) for j, o in enumerate(objetivos)}, index=f)


def entrenar(cfg, tabla_norm, tabla_diaria, variables, objetivos, estad, N, entren, epocas, dispositivo,
             val=None, paciencia=None, mostrar_cada=10):
    """Entrena una red nueva (semilla cfg.SEMILLA) con las muestras cuyo día objetivo cae en entren = (ini, fin).
    Si se da val = (ini, fin), al final de cada época predice esos días y guarda pérdida, KGE de caudal, KGE de ET y criterio
    (sin tocar los pesos). paciencia: corta si el criterio no mejora en ese número de épocas (None = todas las épocas).
    Devuelve (red al final, historial por época, pesos de la mejor época según el criterio o None si no hay val)."""
    fijar_semilla(cfg.SEMILLA)
    Xe, ye, _ = fl.crear_ventanas(tabla_norm, variables, objetivos, N, *entren)
    Xe, ye = torch.from_numpy(Xe), torch.from_numpy(ye)
    if val is not None:
        Xv, yv, _ = fl.crear_ventanas(tabla_norm, variables, objetivos, N, *val)
    red = crear_red(cfg, Xe.shape[2], ye.shape[1], dispositivo)
    opt = torch.optim.Adam(red.parameters(), lr=cfg.TASA_APRENDIZAJE)
    gen = torch.Generator().manual_seed(cfg.SEMILLA)
    filas, mejor_crit, mejor_pesos, sin_mejora = [], -np.inf, None, 0
    t0 = time.time()
    for ep in range(1, epocas + 1):
        l_ent = una_epoca(red, opt, Xe, ye, cfg.BATCH, cfg.W_ET, gen, dispositivo)
        fila = {'N': N, 'epoca': ep, 'perdida_entren': l_ent}
        if val is not None:
            zv = torch.from_numpy(predecir(red, Xv, dispositivo))
            fila['perdida_val'] = perdida(zv, torch.from_numpy(yv), cfg.W_ET).item()
            pred = predecir_dias(red, tabla_norm, variables, objetivos, estad, N, *val, dispositivo)
            m = fl.evaluar_q_et(pred, tabla_diaria, *val)
            fila.update({'KGE_Q': m['Q']['KGE'], 'KGE_ET': m['ET']['KGE'], 'criterio': m['criterio']})
            if m['criterio'] > mejor_crit:
                mejor_crit, mejor_pesos, sin_mejora = m['criterio'], copy.deepcopy(red.state_dict()), 0
            else:
                sin_mejora += 1
        filas.append(fila)
        if mostrar_cada and (ep % mostrar_cada == 0 or ep == 1):
            txt = f'  N={N:3d} época {ep:3d}  pérdida entren {l_ent:.4f}'
            if val is not None:
                txt += f'  val {fila["perdida_val"]:.4f}  KGE_Q {fila["KGE_Q"]:.3f}  KGE_ET {fila["KGE_ET"]:.3f}  criterio {fila["criterio"]:.3f}'
            print(txt + f'  ({time.time() - t0:.0f} s)')
        if paciencia is not None and val is not None and sin_mejora >= paciencia:
            print(f'  N={N}: sin mejora en {paciencia} épocas, se corta en la época {ep}')
            break
    return red, pd.DataFrame(filas), mejor_pesos
