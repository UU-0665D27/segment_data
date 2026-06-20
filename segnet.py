"""
segnet.py

Сеть для сегментации + обучение + инференс в одном файле.

Архитектура (полносверточная, переменной глубины):
    input (H, W, C_in)
        -> [Conv2D(k) -> ReLU] x N   (скрытые слои, задаются --layers)
        -> Conv2D(-> 1, k) -> Sigmoid
    output (H, W) в [0, 1] -> *255 на выходе инференса

По умолчанию 3 скрытых слоя k=3 (рецептивное поле 9x9 пикселей) -- этого
достаточно, чтобы сеть учитывала контекст вокруг пикселя, а не только его
точечный цвет. Раньше было 2 слоя (поле 5x5), что слишком мало для разделения
объекта и фона, близких по цвету (типичный случай: лицо на фото) -- в таком
случае сеть быстро упирается в потолок и скатывается к предсказанию
константы. Глубину и размер ядра можно подбирать через --layers.

Перед подачей в сеть все изображения (и при обучении, и при инференсе)
приводятся к единому размеру input_size x input_size через letterbox-ресайз
(масштаб с сохранением пропорций + паддинг нулями). Это нужно, потому что
исходные фото разного разрешения дают разный масштаб объекта в пикселях,
что мешает сети учиться на единых весах. input_size сохраняется внутри
файла весов, поэтому infer всегда применяет тот же ресайз, что был при
обучении, и автоматически приводит маску обратно к исходному разрешению
фото на выходе.

Обучение по умолчанию идет full-batch SGD: градиент усредняется по ВСЕМУ
датасету (или по mini-batch, см. --batch-size) перед каждым шагом
оптимизатора. Это решает другую проблему -- при обучении по одному
изображению за раз градиент очень шумный на разнородном датасете (разные
лица, разный фон), и сеть "мечется" между образцами вместо схождения к
общему признаку объекта (на выходе это выглядит как сеть, которая видит
текстуру/контраст конкретного фото вместо формы объекта). На GPU батчинг
дополнительно дает кратное ускорение (один проход conv2d на весь батч
вместо N последовательных проходов).

Forward и backward написаны вручную на numpy (im2col/col2im), без
torch.autograd -- чтобы логику легко переписать на Rust 1:1.
torch используется ТОЛЬКО как исполнитель той же арифметики на GPU
для инференса (флаг --gpu), без autograd и без nn.Module.

Разметка (вход для обучения) делается отдельной программой annotate.py,
которая сохраняет JSON вида:
{
  "image": "path/to/image.png",
  "width": W, "height": H,
  "polygons": [ {"points": [[x,y], ...]}, ... ]
}

ИСПОЛЬЗОВАНИЕ:

  Обучение:
    python segnet.py train --data ./dataset --epochs 50 --lr 0.01 --out model.pkl

  Обучение с другой глубиной/размером ядра (шире рецептивное поле):
    python segnet.py train --data ./dataset --layers 8x5,8x5,8x3 --out model.pkl

  Обучение на GPU (та же математика, но conv2d + backward на CUDA через torch):
    python segnet.py train --data ./dataset --epochs 50 --lr 0.01 --out model.pkl --gpu

  Инференс (numpy, по умолчанию):
    python segnet.py infer --model model.pkl --image input.png --out mask.png

  Инференс (GPU через torch, тот же формат весов):
    python segnet.py infer --model model.pkl --image input.png --out mask.png --gpu

  Self-test (проверка ручного backward численным градиентом):
    python segnet.py selftest
"""

from __future__ import annotations
import argparse
import glob
import json
import os
import pickle
import time

import cv2
import numpy as np


# ===========================================================================
# 1. ПРЕДОБРАБОТКА ИЗОБРАЖЕНИЙ
# ===========================================================================

def load_image_rgb(path: str) -> np.ndarray:
    """Загружает изображение, возвращает (H, W, 3) uint8 в порядке RGB."""
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def normalize(img_uint8: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 [0,255] -> (H, W, 3) float64 [0.0, 1.0]"""
    return img_uint8.astype(np.float64) / 255.0


def denormalize_mask(mask_float: np.ndarray) -> np.ndarray:
    """(H, W) float [0.0, 1.0] -> (H, W) uint8 [0, 255]"""
    mask_clipped = np.clip(mask_float, 0.0, 1.0)
    return (mask_clipped * 255.0).astype(np.uint8)


def compute_letterbox_params(orig_h: int, orig_w: int, target_size: int) -> dict:
    """
    Считает параметры letterbox-ресайза: масштабирование с сохранением
    соотношения сторон до target_size x target_size, с паддингом по
    меньшей стороне (без искажения формы объекта на фото).

    Возвращает dict с scale, new_h, new_w, pad_top, pad_left -- этого
    достаточно, чтобы и применить ресайз, и потом сделать обратный.
    """
    scale = target_size / max(orig_h, orig_w)
    new_h = max(1, round(orig_h * scale))
    new_w = max(1, round(orig_w * scale))
    pad_top = (target_size - new_h) // 2
    pad_left = (target_size - new_w) // 2
    return {
        "scale": scale, "new_h": new_h, "new_w": new_w,
        "pad_top": pad_top, "pad_left": pad_left,
        "orig_h": orig_h, "orig_w": orig_w, "target_size": target_size,
    }


def resize_image_letterbox(img: np.ndarray, target_size: int, params: dict | None = None) -> tuple[np.ndarray, dict]:
    """
    Приводит изображение (H, W, C) к фиксированному (target_size, target_size, C)
    с сохранением соотношения сторон: масштабирует так, чтобы большая сторона
    стала target_size, затем дополняет нулями (черным) до квадрата по центру.

    Если params передан -- использует готовые параметры (для применения той же
    трансформации к маске, что и к соответствующему изображению).
    Возвращает (resized, params).
    """
    orig_h, orig_w = img.shape[:2]
    if params is None:
        params = compute_letterbox_params(orig_h, orig_w, target_size)

    resized = cv2.resize(img, (params["new_w"], params["new_h"]), interpolation=cv2.INTER_AREA)
    # cv2.resize на (H,W,1) возвращает (H,W) без последней оси -- восстанавливаем её
    if img.ndim == 3 and resized.ndim == 2:
        resized = resized[:, :, None]

    if img.ndim == 3:
        canvas = np.zeros((target_size, target_size, img.shape[2]), dtype=img.dtype)
    else:
        canvas = np.zeros((target_size, target_size), dtype=img.dtype)

    top, left = params["pad_top"], params["pad_left"]
    canvas[top:top + params["new_h"], left:left + params["new_w"]] = resized
    return canvas, params


def unresize_mask_letterbox(mask: np.ndarray, params: dict) -> np.ndarray:
    """
    Обратное преобразование: (target_size, target_size) маска -> исходный
    размер (orig_h, orig_w), убирая паддинг и масштабируя назад.
    """
    top, left = params["pad_top"], params["pad_left"]
    new_h, new_w = params["new_h"], params["new_w"]

    cropped = mask[top:top + new_h, left:left + new_w]
    restored = cv2.resize(cropped, (params["orig_w"], params["orig_h"]), interpolation=cv2.INTER_LINEAR)
    return restored


# ===========================================================================
# 2. РАЗМЕТКА -> МАСКА (рендеринг полигонов из JSON, сохраненного annotate.py)
# ===========================================================================

def rasterize_polygons(width: int, height: int, polygons: list[list[list[int]]]) -> np.ndarray:
    """
    polygons: список полигонов, каждый -- список точек [[x, y], ...]
    Возвращает маску (height, width) uint8 {0, 1}: 1 = объект, 0 = фон.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in polygons:
        if len(poly) < 3:
            continue
        pts = np.array(poly, dtype=np.int32)
        cv2.fillPoly(mask, [pts], color=1)
    return mask


def mask_from_annotation_file(json_path: str) -> tuple[np.ndarray, str]:
    """Загружает JSON разметки и рендерит маску. Возвращает (mask {0,1}, путь к изображению)."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    polygons = [p["points"] for p in data.get("polygons", [])]
    mask = rasterize_polygons(data["width"], data["height"], polygons)
    return mask, data["image"]


# ===========================================================================
# 3. СЕТЬ: ручной forward/backward на numpy (im2col/col2im)
# ===========================================================================

def pad_hw(x: np.ndarray, pad: int) -> np.ndarray:
    """Паддинг нулями по высоте/ширине. x: (H, W, C)."""
    if pad == 0:
        return x
    return np.pad(x, ((pad, pad), (pad, pad), (0, 0)), mode="constant", constant_values=0.0)


def im2col(x: np.ndarray, k: int, pad: int) -> tuple[np.ndarray, int, int]:
    """x: (H, W, C_in) -> col: (H*W, k*k*C_in). Каждая строка -- развернутое окно k x k x C_in."""
    H, W, C = x.shape
    xp = pad_hw(x, pad)
    H_out, W_out = H, W  # stride=1, pad=k//2 -> "same"

    col = np.empty((H_out * W_out, k * k * C), dtype=x.dtype)
    idx = 0
    for i in range(H_out):
        for j in range(W_out):
            patch = xp[i:i + k, j:j + k, :]
            col[idx] = patch.reshape(-1)
            idx += 1
    return col, H_out, W_out


def col2im(dcol: np.ndarray, x_shape: tuple[int, int, int], k: int, pad: int) -> np.ndarray:
    """Обратная к im2col: суммирует градиенты перекрывающихся окон обратно в (H, W, C)."""
    H, W, C = x_shape
    Hp, Wp = H + 2 * pad, W + 2 * pad
    dxp = np.zeros((Hp, Wp, C), dtype=dcol.dtype)

    idx = 0
    for i in range(H):
        for j in range(W):
            patch_grad = dcol[idx].reshape(k, k, C)
            dxp[i:i + k, j:j + k, :] += patch_grad
            idx += 1

    if pad == 0:
        return dxp
    return dxp[pad:-pad, pad:-pad, :]


class Conv2D:
    """Свертка 'same' (stride=1, pad=k//2). Веса: (k, k, C_in, C_out), bias: (C_out,)."""

    def __init__(self, c_in: int, c_out: int, k: int = 3, seed: int | None = None):
        self.c_in, self.c_out, self.k = c_in, c_out, k
        self.pad = k // 2

        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / (k * k * c_in))  # He-инициализация (далее ReLU)
        self.W = rng.normal(0.0, scale, size=(k, k, c_in, c_out)).astype(np.float64)
        self.b = np.zeros((c_out,), dtype=np.float64)

        self._cache = None
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x: np.ndarray) -> np.ndarray:
        H, W, C = x.shape
        col, H_out, W_out = im2col(x, self.k, self.pad)
        W_flat = self.W.reshape(-1, self.c_out)

        y = (col @ W_flat + self.b).reshape(H_out, W_out, self.c_out)
        self._cache = (x.shape, col)
        return y

    def backward(self, dy: np.ndarray) -> np.ndarray:
        x_shape, col = self._cache
        H, W, C_out = dy.shape
        dy_flat = dy.reshape(H * W, C_out)

        self.dW = (col.T @ dy_flat).reshape(self.W.shape)
        self.db = dy_flat.sum(axis=0)

        W_flat = self.W.reshape(-1, self.c_out)
        dcol = dy_flat @ W_flat.T
        return col2im(dcol, x_shape, self.k, self.pad)

    def step(self, lr: float):
        self.W -= lr * self.dW
        self.b -= lr * self.db

    def state_dict(self) -> dict:
        return {"W": self.W, "b": self.b, "k": self.k, "c_in": self.c_in, "c_out": self.c_out}

    def load_state_dict(self, state: dict):
        self.W = np.array(state["W"], dtype=np.float64)
        self.b = np.array(state["b"], dtype=np.float64)
        self.k = int(state["k"])
        self.c_in = int(state["c_in"])
        self.c_out = int(state["c_out"])
        self.pad = self.k // 2


class ReLU:
    def __init__(self):
        self._mask = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return x * self._mask

    def backward(self, dy: np.ndarray) -> np.ndarray:
        return dy * self._mask


class Sigmoid:
    def __init__(self):
        self._y = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        y = np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))
        self._y = y
        return y

    def backward(self, dy: np.ndarray) -> np.ndarray:
        y = self._y
        return dy * y * (1.0 - y)


# ===========================================================================
# 3b. GPU-БЛОКИ: те же слои, но на torch-тензорах, с РУЧНЫМ backward
# ===========================================================================
#
# torch здесь используется только как исполнитель тензорной арифметики на
# GPU (conv2d/conv_transpose2d/матричные операции). autograd НЕ используется
# ни для forward, ни для backward -- градиенты выводятся и считаются явно,
# той же математикой, что и в numpy-версии выше (просто свертка реализована
# через cuDNN conv2d вместо ручного im2col, что и дает ускорение).
#
# Формат весов идентичен Conv2D (numpy): (k, k, C_in, C_out) и (C_out,) --
# при сохранении/загрузке конвертируется в layout torch (C_out, C_in, k, k).

def _gpu_conv2d_backward(x, W, dy, pad):
    """
    Градиент свертки (stride=1) без autograd, через стандартные тождества:
        x:  (N, C_in,  H, W)
        W:  (C_out, C_in, k, k)
        dy: (N, C_out, H, W)  -- градиент по выходу

    dW    = sum по batch N от корреляции x[n] и dy[n]
    dx    = conv_transpose2d(dy, W, ...)  -- "обратная" свертка
    db    = sum(dy) по N,H,W

    Реализация dW честно идет по элементам батча (для нашей сети N=1,
    т.к. обучение идет по одному изображению за раз, так что цикл
    вырождается в одну итерацию; код общий ради корректности при N>1).
    """
    import torch
    import torch.nn.functional as F

    N, C_in, H, W_ = x.shape
    C_out, _, k, _ = W.shape

    dW = torch.zeros_like(W)
    for n in range(N):
        # корреляция x[n] (как "вход", C_in каналов) с dy[n] (как "ядра", C_out штук)
        # conv2d ожидает вход (1, C_in, H, W) и веса (C_out, C_in, kh, kw)
        xn = x[n:n + 1]                      # (1, C_in, H, W)
        dyn = dy[n:n + 1].permute(1, 0, 2, 3)  # (C_out, 1, H, W) -> веса для группированной свертки

        # Группированная свертка с groups=C_in: каждый входной канал xn сворачивается
        # СО ВСЕМИ dy-ядрами по отдельности -> даст C_in*C_out выходных каналов.
        xn_grouped = xn.repeat(1, 1, 1, 1)  # (1, C_in, H, W)
        # веса формы (C_in * C_out, 1, H, W) -- по одному ядру dy на каждый входной канал
        weight = dyn.repeat(C_in, 1, 1, 1)  # (C_in*C_out, 1, H, W)

        out = F.conv2d(xn_grouped, weight, padding=pad, groups=C_in)
        # out: (1, C_in*C_out, kh, kw)

        kh, kw = out.shape[-2], out.shape[-1]
        top = (kh - k) // 2
        left = (kw - k) // 2
        out = out[:, :, top:top + k, left:left + k]  # (1, C_in*C_out, k, k)

        out = out.reshape(C_in, C_out, k, k).permute(1, 0, 2, 3)  # -> (C_out, C_in, k, k)
        dW += out

    # --- db: сумма dy по N, H, W ---
    db = dy.sum(dim=(0, 2, 3))

    # --- dx: транспонированная свертка с тем же W ---
    dx = F.conv_transpose2d(dy, W, padding=pad)

    return dx, dW, db


class GPUConv2D:
    """Свертка 'same' (stride=1, pad=k//2) на torch-тензорах с ручным backward."""

    def __init__(self, c_in: int, c_out: int, k: int, device, seed: int | None = None):
        import torch

        self.c_in, self.c_out, self.k = c_in, c_out, k
        self.pad = k // 2
        self.device = device

        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / (k * k * c_in))
        # Генерируем в layout (k, k, C_in, C_out) -- идентично numpy Conv2D,
        # затем транспонируем в layout torch (C_out, C_in, k, k). Так при
        # одинаковом seed веса CPU- и GPU-версий побитово совпадают.
        W_np_khwc = rng.normal(0.0, scale, size=(k, k, c_in, c_out)).astype(np.float32)
        W_np = np.transpose(W_np_khwc, (3, 2, 0, 1)).copy()  # -> (C_out, C_in, k, k)

        self.W = torch.tensor(W_np, device=device)
        self.b = torch.zeros(c_out, dtype=torch.float32, device=device)

        self._cache = None
        self.dW = torch.zeros_like(self.W)
        self.db = torch.zeros_like(self.b)

    def forward(self, x):
        import torch.nn.functional as F
        y = F.conv2d(x, self.W, self.b, padding=self.pad)
        self._cache = x
        return y

    def backward(self, dy):
        x = self._cache
        dx, dW, db = _gpu_conv2d_backward(x, self.W, dy, self.pad)
        self.dW, self.db = dW, db
        return dx

    def step(self, lr: float):
        self.W -= lr * self.dW
        self.b -= lr * self.db

    def to_numpy_state(self) -> dict:
        # (C_out, C_in, k, k) torch -> (k, k, C_in, C_out) numpy, как у Conv2D
        W_np = self.W.detach().cpu().numpy().transpose(2, 3, 1, 0).astype(np.float64)
        b_np = self.b.detach().cpu().numpy().astype(np.float64)
        return {"W": W_np, "b": b_np, "k": self.k, "c_in": self.c_in, "c_out": self.c_out}

    def load_from_numpy_state(self, state: dict):
        import torch
        W_np = np.transpose(state["W"], (3, 2, 0, 1)).astype(np.float32)  # -> (C_out, C_in, k, k)
        self.W = torch.tensor(W_np, device=self.device)
        self.b = torch.tensor(state["b"].astype(np.float32), device=self.device)
        self.k = int(state["k"])
        self.c_in = int(state["c_in"])
        self.c_out = int(state["c_out"])
        self.pad = self.k // 2


class GPUReLU:
    def __init__(self):
        self._mask = None

    def forward(self, x):
        self._mask = (x > 0).float()
        return x * self._mask

    def backward(self, dy):
        return dy * self._mask


class GPUSigmoid:
    def __init__(self):
        self._y = None

    def forward(self, x):
        import torch
        y = torch.sigmoid(x)
        self._y = y
        return y

    def backward(self, dy):
        y = self._y
        return dy * y * (1.0 - y)


class GPUSegNet:
    """
    Та же архитектура, что SegNet (numpy): произвольная глубина из
    Conv->ReLU блоков, последний слой Conv->Sigmoid. Работает на
    torch-тензорах формы (1, C, H, W), backward -- ручной
    (см. _gpu_conv2d_backward), без autograd.

    layers -- список (channels, k) для скрытых слоев, см. SegNet.
    """

    def __init__(self, c_in: int, layers: list[tuple[int, int]] | None = None,
                 device=None, seed: int | None = 0):
        if layers is None:
            layers = [(8, 3), (8, 3)]

        self.device = device
        self.convs: list[GPUConv2D] = []
        self.relus: list[GPUReLU] = []

        c_prev = c_in
        for i, (c_out, k) in enumerate(layers):
            layer_seed = None if seed is None else seed + i
            self.convs.append(GPUConv2D(c_prev, c_out, k, device, seed=layer_seed))
            self.relus.append(GPUReLU())
            c_prev = c_out

        out_k = layers[-1][1] if layers else 3
        out_seed = None if seed is None else seed + len(layers)
        self.conv_out = GPUConv2D(c_prev, 1, out_k, device, seed=out_seed)
        self.sigmoid = GPUSigmoid()

    def receptive_field(self) -> int:
        ks = [c.k for c in self.convs] + [self.conv_out.k]
        return 1 + sum(k - 1 for k in ks)

    def forward(self, x_hwc_np: np.ndarray):
        """x_hwc_np: (H, W, C_in) numpy [0,1] -> torch (H, W) на device. Удобно для инференса одного фото."""
        import torch
        x = torch.tensor(x_hwc_np, dtype=torch.float32, device=self.device)
        x = x.permute(2, 0, 1).unsqueeze(0)  # (1, C_in, H, W)
        out = self._forward_nchw(x)
        return out[0, 0]  # (H, W) torch на device

    def backward(self, dloss_dy):
        """dloss_dy: torch (H, W) на device -- градиент по выходу сети для одного изображения."""
        dy = dloss_dy.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        return self._backward_nchw(dy)

    def forward_batch(self, x_nhwc_np: np.ndarray):
        """
        x_nhwc_np: (N, H, W, C_in) numpy [0,1] -> torch (N, H, W) на device.
        Прогоняет ЦЕЛУЮ партию изображений одним forward-проходом (а не по
        одному) -- так градиент на backward усредняется по N образцам сразу,
        что радикально снижает шум обновлений по сравнению с SGD по одному
        изображению за раз (критично при небольшом и разнородном датасете).
        """
        import torch
        x = torch.tensor(x_nhwc_np, dtype=torch.float32, device=self.device)
        x = x.permute(0, 3, 1, 2)  # (N, C_in, H, W)
        out = self._forward_nchw(x)
        return out[:, 0, :, :]  # (N, H, W) торч на device

    def backward_batch(self, dloss_dy):
        """dloss_dy: torch (N, H, W) на device -- градиент по выходу сети для целой партии."""
        dy = dloss_dy.unsqueeze(1)  # (N, 1, H, W)
        return self._backward_nchw(dy)

    def _forward_nchw(self, x):
        """Общий forward: x уже (N, C_in, H, W) torch. Возвращает (N, 1, H, W)."""
        h = x
        for conv, relu in zip(self.convs, self.relus):
            h = conv.forward(h)
            h = relu.forward(h)
        h = self.conv_out.forward(h)
        h = self.sigmoid.forward(h)
        return h

    def _backward_nchw(self, dy):
        """Общий backward: dy уже (N, 1, H, W) torch -- градиент по выходу сигмоиды."""
        dy = self.sigmoid.backward(dy)
        dy = self.conv_out.backward(dy)
        for conv, relu in zip(reversed(self.convs), reversed(self.relus)):
            dy = relu.backward(dy)
            dy = conv.backward(dy)
        return dy

    def grad_global_norm(self) -> float:
        """L2-норма всех градиентов сети (для диагностики и clipping)."""
        sq = self.conv_out.dW.pow(2).sum() + self.conv_out.db.pow(2).sum()
        for conv in self.convs:
            sq = sq + conv.dW.pow(2).sum() + conv.db.pow(2).sum()
        return float(sq.sqrt().item())

    def clip_grad(self, max_norm: float):
        """
        Обрезает все градиенты сети так, чтобы их общая L2-норма не превышала
        max_norm. Без этого при большом lr и резких локальных градиентах
        (типично для сильно несбалансированных масок -- объект занимает
        малую долю кадра) обновление весов может 'выбить' почти все ReLU
        в отрицательную область -- сеть перестает реагировать на вход и
        откатывается к предсказанию константы (ровно то, что наблюдалось:
        loss застывает на уровне бинарной энтропии базовой частоты класса).
        """
        norm = self.grad_global_norm()
        if norm <= max_norm or norm == 0.0:
            return norm
        scale = max_norm / norm
        for conv in self.convs:
            conv.dW *= scale
            conv.db *= scale
        self.conv_out.dW *= scale
        self.conv_out.db *= scale
        return norm

    def dead_relu_fraction(self) -> float:
        """Средняя по всем ReLU-слоям доля 'погасших' нейронов на последнем forward."""
        fracs = [1.0 - float(relu._mask.float().mean().item()) for relu in self.relus if relu._mask is not None]
        return float(np.mean(fracs)) if fracs else 0.0

    def step(self, lr: float):
        for conv in self.convs:
            conv.step(lr)
        self.conv_out.step(lr)

    def save(self, path: str, input_size: int | None = None):
        state = {
            "convs": [c.to_numpy_state() for c in self.convs],
            "conv_out": self.conv_out.to_numpy_state(),
            "input_size": input_size,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)

    def load(self, path: str) -> int | None:
        """Возвращает input_size, сохраненный с моделью (None для старых файлов без ресайза)."""
        with open(path, "rb") as f:
            state = pickle.load(f)

        if "conv1" in state:  # обратная совместимость со старым форматом
            self.convs = [GPUConv2D(1, 1, state["conv1"]["k"], self.device, seed=None)]
            self.convs[0].load_from_numpy_state(state["conv1"])
            self.relus = [GPUReLU()]
            self.conv_out = GPUConv2D(1, 1, state["conv2"]["k"], self.device, seed=None)
            self.conv_out.load_from_numpy_state(state["conv2"])
            return None

        self.convs = []
        self.relus = []
        for conv_state in state["convs"]:
            conv = GPUConv2D(1, 1, conv_state["k"], self.device, seed=None)
            conv.load_from_numpy_state(conv_state)
            self.convs.append(conv)
            self.relus.append(GPUReLU())

        self.conv_out = GPUConv2D(1, 1, state["conv_out"]["k"], self.device, seed=None)
        self.conv_out.load_from_numpy_state(state["conv_out"])
        return state.get("input_size")


class SegNet:
    """
    Полносверточная сеть произвольной глубины:

        Conv2D(c_in -> h1, k1) -> ReLU
        Conv2D(h1   -> h2, k2) -> ReLU
        ...
        Conv2D(hN   -> 1,  kN) -> Sigmoid

    forward: (H, W, C_in) [0,1] -> (H, W) [0,1]

    layers -- список (channels, k) для СКРЫТЫХ слоев, например [(8,3),(8,3)].
    Последний слой (-> 1 канал, Sigmoid) добавляется автоматически.

    Рецептивное поле растет с глубиной: для N слоев с ядрами k_i суммарное
    рецептивное поле = 1 + sum(k_i - 1). Например, два слоя k=3 дают поле
    5x5 (слишком мало, чтобы отличить лицо от фона по текстуре/форме).
    Три слоя k=3 дают 7x7, слой с k=5 + два k=3 дают 9x9 и т.д. -- большее
    поле позволяет сети учитывать контекст вокруг пикселя, а не только его
    locally-локальный цвет.
    """

    def __init__(self, c_in: int = 3, layers: list[tuple[int, int]] | None = None, seed: int | None = 0):
        if layers is None:
            layers = [(8, 3), (8, 3)]  # совместимо со старым поведением (hidden=8, k=3, 2 слоя)

        self.convs: list[Conv2D] = []
        self.relus: list[ReLU] = []

        c_prev = c_in
        for i, (c_out, k) in enumerate(layers):
            layer_seed = None if seed is None else seed + i
            self.convs.append(Conv2D(c_prev, c_out, k=k, seed=layer_seed))
            self.relus.append(ReLU())
            c_prev = c_out

        # выходной слой: c_prev -> 1 канал, тот же k, что у последнего скрытого слоя
        out_k = layers[-1][1] if layers else 3
        out_seed = None if seed is None else seed + len(layers)
        self.conv_out = Conv2D(c_prev, 1, k=out_k, seed=out_seed)
        self.sigmoid = Sigmoid()

    def receptive_field(self) -> int:
        """Суммарное рецептивное поле сети (сторона квадрата в пикселях)."""
        ks = [c.k for c in self.convs] + [self.conv_out.k]
        return 1 + sum(k - 1 for k in ks)

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = x
        for conv, relu in zip(self.convs, self.relus):
            h = conv.forward(h)
            h = relu.forward(h)
        h = self.conv_out.forward(h)
        h = self.sigmoid.forward(h)
        return h[:, :, 0]

    def backward(self, dloss_dy: np.ndarray):
        dy = dloss_dy[:, :, None]
        dy = self.sigmoid.backward(dy)
        dy = self.conv_out.backward(dy)
        for conv, relu in zip(reversed(self.convs), reversed(self.relus)):
            dy = relu.backward(dy)
            dy = conv.backward(dy)
        return dy

    def grad_global_norm(self) -> float:
        """L2-норма всех градиентов сети (для диагностики и clipping)."""
        sq = float(np.sum(self.conv_out.dW ** 2)) + float(np.sum(self.conv_out.db ** 2))
        for conv in self.convs:
            sq += float(np.sum(conv.dW ** 2)) + float(np.sum(conv.db ** 2))
        return float(np.sqrt(sq))

    def clip_grad(self, max_norm: float):
        """
        Обрезает все градиенты сети так, чтобы их общая L2-норма не превышала
        max_norm (стандартный gradient clipping). Защищает от 'взрыва'
        обновлений при большом lr -- именно это вызывало коллапс сети
        (ReLU 'умирает', сеть откатывается к предсказанию константы).
        """
        norm = self.grad_global_norm()
        if norm <= max_norm or norm == 0.0:
            return norm
        scale = max_norm / norm
        for conv in self.convs:
            conv.dW *= scale
            conv.db *= scale
        self.conv_out.dW *= scale
        self.conv_out.db *= scale
        return norm

    def dead_relu_fraction(self) -> float:
        """Средняя по всем ReLU-слоям доля 'погасших' (неактивных) нейронов на последнем forward."""
        fracs = [1.0 - float(relu._mask.mean()) for relu in self.relus if relu._mask is not None]
        return float(np.mean(fracs)) if fracs else 0.0

    def step(self, lr: float):
        for conv in self.convs:
            conv.step(lr)
        self.conv_out.step(lr)

    def save(self, path: str, input_size: int | None = None):
        state = {
            "convs": [c.state_dict() for c in self.convs],
            "conv_out": self.conv_out.state_dict(),
            "input_size": input_size,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)

    def load(self, path: str) -> int | None:
        """Возвращает input_size, сохраненный с моделью (None для старых файлов без ресайза)."""
        with open(path, "rb") as f:
            state = pickle.load(f)

        # обратная совместимость со старым форматом (conv1/conv2, фиксированная глубина 2)
        if "conv1" in state:
            self.convs = [Conv2D(1, 1, k=state["conv1"]["k"], seed=None)]
            self.convs[0].load_state_dict(state["conv1"])
            self.relus = [ReLU()]
            self.conv_out = Conv2D(1, 1, k=state["conv2"]["k"], seed=None)
            self.conv_out.load_state_dict(state["conv2"])
            return None

        self.convs = []
        self.relus = []
        for conv_state in state["convs"]:
            conv = Conv2D(1, 1, k=conv_state["k"], seed=None)
            conv.load_state_dict(conv_state)
            self.convs.append(conv)
            self.relus.append(ReLU())

        self.conv_out = Conv2D(1, 1, k=state["conv_out"]["k"], seed=None)
        self.conv_out.load_state_dict(state["conv_out"])
        return state.get("input_size")


# ===========================================================================
# 4. ОБУЧЕНИЕ
# ===========================================================================

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def bce_loss_and_grad(pred: np.ndarray, target: np.ndarray, eps: float = 1e-7, pos_weight: float = 1.0):
    """
    Взвешенный BCE: -mean( w_pos*t*log(p) + (1-t)*log(1-p) )

    pos_weight > 1 увеличивает штраф за пропуск объекта (положительного пикселя).
    Нужен, когда объект занимает малую долю кадра -- без веса сеть может
    тривиально минимизировать loss, просто всегда предсказывая "фон".

    pos_weight=1.0 -- обычный несмещенный BCE (поведение как раньше).

    pred/target могут быть любой формы (H,W) для одного изображения или
    (N,H,W) для батча -- усреднение идет по ВСЕМ элементам массива, так что
    loss на батче автоматически нормирован на N (не растет с размером партии).

    Возвращает (loss: float, d_loss/d_pred: той же формы, что pred)
    """
    p = np.clip(pred, eps, 1.0 - eps)
    n = p.size
    loss = -np.mean(pos_weight * target * np.log(p) + (1.0 - target) * np.log(1.0 - p))
    dloss_dp = (pos_weight * target * (p - 1.0) + (1.0 - target) * p) / (p * (1.0 - p)) / n
    return float(loss), dloss_dp


def bce_loss_and_grad_torch(pred, target, eps: float = 1e-7, pos_weight: float = 1.0):
    """
    Та же математика, что bce_loss_and_grad, но на torch-тензорах (для GPU-пути --
    не нужно гонять данные на CPU и обратно между forward/backward на батче).
    pred/target: torch-тензоры произвольной формы (например (N,H,W)).
    Возвращает (loss: float, d_loss/d_pred: torch-тензор той же формы, что pred).
    """
    import torch
    p = torch.clamp(pred, eps, 1.0 - eps)
    n = p.numel()
    loss = -torch.mean(pos_weight * target * torch.log(p) + (1.0 - target) * torch.log(1.0 - p))
    dloss_dp = (pos_weight * target * (p - 1.0) + (1.0 - target) * p) / (p * (1.0 - p)) / n
    return float(loss.item()), dloss_dp


def estimate_pos_weight(samples: list) -> float:
    """
    Оценивает разумный pos_weight = (доля фона) / (доля объекта) по всему датасету.
    Если объект занимает, например, 9% кадра -- pos_weight ~= 0.91/0.09 ~= 10.1,
    что уравнивает вклад положительного и отрицательного класса в loss.
    """
    total_pos = sum(float(y.sum()) for _, y, _ in samples)
    total_all = sum(float(y.size) for _, y, _ in samples)
    total_neg = total_all - total_pos
    if total_pos <= 0:
        return 1.0
    return total_neg / total_pos


def find_dataset_pairs(data_dir: str) -> list[tuple[str, str]]:
    """Находит пары (изображение, json) в директории по .json файлам разметки."""
    pairs = []
    for jp in sorted(glob.glob(os.path.join(data_dir, "*.json"))):
        base = os.path.splitext(jp)[0]
        img_path = next((base + ext for ext in IMAGE_EXTS if os.path.exists(base + ext)), None)
        if img_path is None:
            print(f"[пропуск] нет изображения для {jp}")
            continue
        pairs.append((img_path, jp))
    return pairs


def load_sample(img_path: str, json_path: str, input_size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Возвращает (x: (H,W,3) float64 [0,1], y: (H,W) float64 {0,1}).

    Если input_size задан, изображение и маска приводятся к фиксированному
    (input_size, input_size) через letterbox-ресайз (сохранение соотношения
    сторон + паддинг). Это позволяет сети видеть объект в едином масштабе
    независимо от исходного разрешения фото и (в дальнейшем) делать батчинг.
    Если input_size=None -- поведение как раньше, без ресайза.
    """
    img_uint8 = load_image_rgb(img_path)

    mask_uint8, _ = mask_from_annotation_file(json_path)
    if mask_uint8.shape[:2] != img_uint8.shape[:2]:
        raise ValueError(
            f"Размер маски {mask_uint8.shape[:2]} != размеру изображения {img_uint8.shape[:2]}"
        )

    if input_size is not None:
        img_uint8, params = resize_image_letterbox(img_uint8, input_size)
        mask_uint8, _ = resize_image_letterbox(mask_uint8, input_size, params=params)

    x = normalize(img_uint8)
    y = mask_uint8.astype(np.float64)
    return x, y


def _load_dataset(data_dir: str, input_size: int | None = None) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Находит пары (image,json) и загружает их в память как (x, y, img_path)."""
    pairs = find_dataset_pairs(data_dir)
    if not pairs:
        raise RuntimeError(f"В {data_dir} не найдено пар (image, json). Сначала разметьте данные через annotate.py")
    print(f"Найдено {len(pairs)} размеченных изображений")

    samples = []
    for img_path, json_path in pairs:
        try:
            samples.append(load_sample(img_path, json_path, input_size=input_size) + (img_path,))
        except Exception as e:
            print(f"[пропуск] {img_path}: {e}")
    if not samples:
        raise RuntimeError("Не удалось загрузить ни одного валидного образца")
    return samples


def train(data_dir: str, epochs: int, lr: float, layers: list[tuple[int, int]],
          seed: int, out_path: str, log_every: int = 1, use_gpu: bool = False,
          pos_weight: float | None = None, clip_norm: float = 5.0,
          input_size: int | None = 256, batch_size: int | None = None):
    samples = _load_dataset(data_dir, input_size=input_size)
    c_in = samples[0][0].shape[2]
    n_samples = len(samples)

    if batch_size is None or batch_size <= 0:
        batch_size = n_samples  # full-batch по умолчанию: весь датасет = одна партия

    if input_size is not None:
        print(f"Все изображения приведены к {input_size}x{input_size} (letterbox-ресайз)")

    if pos_weight is None:
        pos_weight = estimate_pos_weight(samples)
    print(f"pos_weight = {pos_weight:.3f} (автоматически по доле объекта в датасете)")

    if use_gpu:
        return _train_gpu(samples, c_in, epochs, lr, layers, seed, out_path,
                           log_every, pos_weight, clip_norm, input_size, batch_size)

    net = SegNet(c_in=c_in, layers=layers, seed=seed)
    print(f"Старт обучения (CPU/numpy): {n_samples} образцов, batch_size={batch_size}, "
          f"{epochs} эпох, lr={lr}, layers={layers}, "
          f"receptive_field={net.receptive_field()}x{net.receptive_field()}")
    print("Внимание: батчинг на CPU/numpy реализован через усреднение градиентов "
          "по mini-batch (без переписывания im2col под batch-измерение) -- корректно "
          "стабилизирует обучение, но не ускоряет его (в отличие от --gpu)")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        epoch_loss = 0.0
        grad_norm_sum = 0.0
        dead_relu_sum = 0.0
        last_pred = None
        order = np.random.permutation(n_samples)
        n_batches = 0

        for batch_start in range(0, n_samples, batch_size):
            batch_idx = order[batch_start:batch_start + batch_size]
            actual_bs = len(batch_idx)

            # Усредняем градиент по mini-batch: прогоняем каждое изображение
            # forward/backward отдельно (im2col рассчитан на одно изображение),
            # но накапливаем dW/db в среднее, а не делаем step после каждого --
            # эффект на обновление весов идентичен настоящему батч-градиенту.
            accum_dW = [np.zeros_like(c.W) for c in net.convs] + [np.zeros_like(net.conv_out.W)]
            accum_db = [np.zeros_like(c.b) for c in net.convs] + [np.zeros_like(net.conv_out.b)]
            batch_loss = 0.0

            for idx in batch_idx:
                x, y, _ = samples[idx]
                pred = net.forward(x)
                loss, dloss_dp = bce_loss_and_grad(pred, y, pos_weight=pos_weight)
                net.backward(dloss_dp)

                for i, conv in enumerate(net.convs):
                    accum_dW[i] += conv.dW
                    accum_db[i] += conv.db
                accum_dW[-1] += net.conv_out.dW
                accum_db[-1] += net.conv_out.db

                batch_loss += loss
                dead_relu_sum += net.dead_relu_fraction()
                last_pred = pred

            for i, conv in enumerate(net.convs):
                conv.dW = accum_dW[i] / actual_bs
                conv.db = accum_db[i] / actual_bs
            net.conv_out.dW = accum_dW[-1] / actual_bs
            net.conv_out.db = accum_db[-1] / actual_bs

            raw_norm = net.clip_grad(clip_norm)
            net.step(lr)

            epoch_loss += batch_loss
            grad_norm_sum += raw_norm
            n_batches += 1

        epoch_loss /= n_samples
        avg_grad_norm = grad_norm_sum / n_batches
        avg_dead_relu = dead_relu_sum / n_samples

        if epoch % log_every == 0 or epoch == epochs:
            print(
                f"epoch {epoch:4d}/{epochs}  loss={epoch_loss:.6f}  "
                f"grad_norm={avg_grad_norm:.3f}  dead_relu={avg_dead_relu*100:.1f}%  "
                f"pred[min={last_pred.min():.3f} max={last_pred.max():.3f}]  "
                f"time={time.time()-t0:.2f}s"
            )

    net.save(out_path, input_size=input_size)
    print(f"Модель сохранена: {out_path}")
    return net


def _train_gpu(samples, c_in: int, epochs: int, lr: float, layers: list[tuple[int, int]],
                seed: int, out_path: str, log_every: int,
                pos_weight: float, clip_norm: float, input_size: int | None,
                batch_size: int):
    """
    Обучение на GPU с НАСТОЯЩИМ батчингом: на каждом шаге целая mini-batch
    изображений (N, H, W, C) прогоняется через сеть ОДНИМ forward-проходом
    (GPUSegNet.forward_batch), loss усредняется по batch_size*H*W элементам,
    градиент считается один раз на всю партию и используется для одного
    шага SGD.

    Это принципиально отличается от прежнего варианта (по одному изображению
    за шаг): там градиент на каждом шаге был оценкой по ОДНОМУ образцу --
    очень шумной при разнородном датасете (разные лица, разный фон),
    из-за чего обучение "металось" между образцами вместо плавной сходимости
    к общему признаку "объект". Усреднение по батчу решает эту проблему --
    стандартный прием для малых датасетов.

    pos_weight компенсирует дисбаланс классов (объект обычно занимает малую
    долю кадра). clip_norm ограничивает L2-норму градиента -- без этого при
    разреженной маске и большом lr сеть может "взорваться" (ReLU гасится
    почти всюду) и откатиться к предсказанию константы.
    """
    import torch

    if not torch.cuda.is_available():
        print("CUDA недоступна, обучение на GPU невозможно -- считаю на CPU через torch "
              "(будет не быстрее numpy-версии, но архитектура та же)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")

    net = GPUSegNet(c_in=c_in, layers=layers, device=device, seed=seed)
    n_samples = len(samples)
    print(f"Старт обучения (GPU/torch, батч-градиент): {n_samples} образцов, "
          f"batch_size={batch_size}, {epochs} эпох, lr={lr}, layers={layers}, "
          f"receptive_field={net.receptive_field()}x{net.receptive_field()}")

    # Все изображения уже одного размера (letterbox-ресайз) -- складываем в
    # единый numpy-массив один раз, чтобы не пересобирать на каждой эпохе.
    all_x = np.stack([s[0] for s in samples], axis=0)  # (n_samples, H, W, C)
    all_y = np.stack([s[1] for s in samples], axis=0)  # (n_samples, H, W)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        epoch_loss = 0.0
        grad_norm_sum = 0.0
        dead_relu_sum = 0.0
        last_pred_np = None
        order = np.random.permutation(n_samples)
        n_batches = 0

        for batch_start in range(0, n_samples, batch_size):
            batch_idx = order[batch_start:batch_start + batch_size]
            x_batch = all_x[batch_idx]   # (B, H, W, C)
            y_batch = all_y[batch_idx]   # (B, H, W)

            pred_t = net.forward_batch(x_batch)                # torch (B, H, W) на device
            y_t = torch.tensor(y_batch, dtype=torch.float32, device=device)

            loss, dloss_dp = bce_loss_and_grad_torch(pred_t, y_t, pos_weight=pos_weight)
            net.backward_batch(dloss_dp)
            raw_norm = net.clip_grad(clip_norm)
            net.step(lr)

            epoch_loss += loss * len(batch_idx)
            grad_norm_sum += raw_norm
            dead_relu_sum += net.dead_relu_fraction() * len(batch_idx)
            last_pred_np = pred_t.detach().cpu().numpy()
            n_batches += 1

        epoch_loss /= n_samples
        avg_grad_norm = grad_norm_sum / n_batches
        avg_dead_relu = dead_relu_sum / n_samples

        if epoch % log_every == 0 or epoch == epochs:
            print(
                f"epoch {epoch:4d}/{epochs}  loss={epoch_loss:.6f}  "
                f"grad_norm={avg_grad_norm:.3f}  dead_relu={avg_dead_relu*100:.1f}%  "
                f"pred[min={last_pred_np.min():.3f} max={last_pred_np.max():.3f}]  "
                f"time={time.time()-t0:.2f}s"
            )

    net.save(out_path, input_size=input_size)
    print(f"Модель сохранена: {out_path}")
    return net
    print(f"Модель сохранена: {out_path}")
    return net


# ===========================================================================
# 5. ИНФЕРЕНС (numpy по умолчанию, опционально torch+GPU с теми же весами)
# ===========================================================================

def run_numpy(model_path: str, img_uint8: np.ndarray) -> tuple[np.ndarray, dict | None]:
    """
    img_uint8: (H, W, 3) uint8 -- исходное изображение (БЕЗ предварительной
    нормализации/ресайза, это делается внутри в соответствии с настройками
    сохраненной модели).

    Возвращает (pred (H',W') float [0,1] в масштабе сети, letterbox_params
    или None если модель обучена без ресайза). letterbox_params нужны,
    чтобы потом привести маску обратно к исходному разрешению фото.
    """
    net = SegNet(c_in=img_uint8.shape[2], layers=[(1, 3)], seed=0)  # параметры перетрутся load()
    input_size = net.load(model_path)

    params = None
    if input_size is not None:
        img_uint8, params = resize_image_letterbox(img_uint8, input_size)

    x_norm = normalize(img_uint8)
    pred = net.forward(x_norm)
    return pred, params


def run_gpu(model_path: str, img_uint8: np.ndarray) -> tuple[np.ndarray, dict | None]:
    """
    GPU-инференс той же арифметики средствами torch (без autograd, без nn.Module).
    torch здесь -- только исполнитель матричных операций на видеокарте.
    Структура сети (число слоев, каналов, k) и input_size восстанавливаются
    из файла весов, поэтому работает для любой глубины/настройки ресайза,
    сохраненной train().
    """
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("CUDA недоступна, считаю на CPU через torch")

    net = GPUSegNet(c_in=img_uint8.shape[2], layers=[(1, 3)], device=device, seed=0)  # перетрется load()
    input_size = net.load(model_path)

    params = None
    if input_size is not None:
        img_uint8, params = resize_image_letterbox(img_uint8, input_size)

    x_norm = normalize(img_uint8)
    with torch.no_grad():
        out = net.forward(x_norm)

    return out.cpu().numpy(), params


def segment_image(model_path: str, image_path: str, use_gpu: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """
    Возвращает (mask_uint8 (H,W) [0,255], original_image_uint8 (H,W,3)).
    Маска всегда приводится к ИСХОДНОМУ размеру фото, даже если внутри сеть
    работала на уменьшенной letterbox-версии (input_size из модели).
    """
    img_uint8 = load_image_rgb(image_path)
    pred, params = run_gpu(model_path, img_uint8) if use_gpu else run_numpy(model_path, img_uint8)

    mask_small = denormalize_mask(pred)
    if params is not None:
        mask_uint8 = unresize_mask_letterbox(mask_small, params)
    else:
        mask_uint8 = mask_small

    return mask_uint8, img_uint8


def make_overlay(img_rgb: np.ndarray, mask_uint8: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    Накладывает маску на изображение красным полупрозрачным цветом --
    удобно для быстрой визуальной проверки "правильная ли область/позиция",
    без необходимости сравнивать два отдельных файла (фото и маску) вручную.

    img_rgb: (H, W, 3) uint8. mask_uint8: (H, W) uint8 [0,255].
    Возвращает (H, W, 3) uint8 в порядке RGB (можно сохранять как обычное фото).
    """
    mask_norm = mask_uint8.astype(np.float64) / 255.0  # [0,1]
    red_layer = np.zeros_like(img_rgb, dtype=np.float64)
    red_layer[:, :, 0] = 255.0  # красный канал в RGB

    blend_weight = (mask_norm * alpha)[:, :, None]  # (H,W,1)
    overlay = img_rgb.astype(np.float64) * (1.0 - blend_weight) + red_layer * blend_weight
    return np.clip(overlay, 0, 255).astype(np.uint8)


# ===========================================================================
# 6. SELF-TEST (численная проверка ручного backward)
# ===========================================================================

def selftest():
    rng = np.random.default_rng(42)
    H, W, C = 7, 7, 2
    x = rng.normal(size=(H, W, C))
    target = rng.integers(0, 2, size=(H, W)).astype(np.float64)

    # Проверяем на 3-слойной сети (как ту, что будет реально использоваться) --
    # тест должен пройти на первом скрытом слое (net.convs[0]) независимо от глубины.
    net = SegNet(c_in=C, layers=[(4, 3), (4, 3)], seed=1)
    print(f"Тестовая сеть: layers=[(4,3),(4,3)], receptive_field={net.receptive_field()}x{net.receptive_field()}")

    def forward_loss(x_):
        out = net.forward(x_)
        return float(np.mean((out - target) ** 2))

    out = net.forward(x)
    dloss_dy = 2.0 * (out - target) / (H * W)
    net.backward(dloss_dy)
    analytic_dW1 = net.convs[0].dW.copy()

    eps = 1e-5
    coords = [(0, 0, 0, 0), (1, 1, 1, 2), (2, 0, 1, 3)]
    print("Проверка градиента convs[0].W (численный vs аналитический):")
    ok = True
    for (i, j, ci, co) in coords:
        orig = net.convs[0].W[i, j, ci, co]
        net.convs[0].W[i, j, ci, co] = orig + eps
        loss_plus = forward_loss(x)
        net.convs[0].W[i, j, ci, co] = orig - eps
        loss_minus = forward_loss(x)
        net.convs[0].W[i, j, ci, co] = orig

        numeric = (loss_plus - loss_minus) / (2 * eps)
        analytic = analytic_dW1[i, j, ci, co]
        diff = abs(numeric - analytic)
        print(f"  idx={i,j,ci,co}: numeric={numeric:.6f}, analytic={analytic:.6f}, diff={diff:.2e}")
        ok &= diff < 1e-4

    print("OK" if ok else "FAILED")


def parse_layers_spec(spec: str) -> list[tuple[int, int]]:
    """
    Парсит строку вида "8x3,8x3" -> [(8,3), (8,3)] -- список скрытых слоев
    (channels x kernel_size). Каждый слой -- Conv2D(channels, k) -> ReLU.

    Чем больше слоев и/или больше k, тем шире рецептивное поле сети (область
    вокруг пикселя, которую она "видит") -- важно для задач, где объект
    нельзя отличить от фона по одному пикселю (например, лицо на фото).
    """
    layers = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "x" not in part:
            raise argparse.ArgumentTypeError(
                f"Неверный формат слоя '{part}', ожидается 'каналыxразмер_ядра', например '8x3'"
            )
        c_str, k_str = part.split("x")
        layers.append((int(c_str), int(k_str)))
    if not layers:
        raise argparse.ArgumentTypeError("Список слоев пуст")
    return layers


# ===========================================================================
# 7. CLI
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="SegNet: обучение и инференс сегментации")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="обучение на размеченных данных (annotate.py)")
    p_train.add_argument("--data", required=True, help="директория с парами image+json")
    p_train.add_argument("--epochs", type=int, default=50)
    p_train.add_argument("--lr", type=float, default=0.01,
                          help="learning rate. Большие значения (0.5, даже 0.05) могут вызывать "
                               "коллапс сети на разреженных низкоконтрастных масках (объект слабо "
                               "отличается от фона по цвету, как кожа лица) -- loss застывает на "
                               "уровне предсказания константы. 0.01 дает стабильную сходимость")
    p_train.add_argument("--layers", type=str, default="8x3,8x3,8x3",
                          help="скрытые слои в формате 'каналыxk,каналыxk,...', например '8x3,8x3,8x3'. "
                               "Больше слоев/больше k -- шире рецептивное поле сети (видит больший "
                               "контекст вокруг пикселя, а не только его локальный цвет). "
                               "По умолчанию 3 слоя k=3 -> поле 9x9 (вместо прежних 2 слоев -> 5x5)")
    p_train.add_argument("--seed", type=int, default=0)
    p_train.add_argument("--out", default="model.pkl")
    p_train.add_argument("--log-every", type=int, default=1)
    p_train.add_argument("--gpu", action="store_true", help="обучать на GPU через torch (быстрее на больших датасетах)")
    p_train.add_argument("--pos-weight", type=float, default=None,
                          help="вес положительного класса в BCE (компенсация дисбаланса -- объект "
                               "обычно занимает малую долю кадра). По умолчанию считается автоматически "
                               "по датасету (доля фона / доля объекта)")
    p_train.add_argument("--clip-norm", type=float, default=5.0,
                          help="максимальная L2-норма градиента (gradient clipping). Защищает от "
                               "взрыва обновлений весов при разреженных масках")
    p_train.add_argument("--input-size", type=int, default=256,
                          help="приводить все изображения и маски к input_size x input_size "
                               "(letterbox: масштаб с сохранением пропорций + паддинг) перед "
                               "подачей в сеть. Нужно, т.к. фото разного разрешения дают разный "
                               "масштаб объекта в пикселях, что мешает обучению единой сетью. "
                               "0 или отрицательное значение отключает ресайз (старое поведение, "
                               "сеть видит фото в исходном разрешении)")
    p_train.add_argument("--batch-size", type=int, default=0,
                          help="размер mini-batch -- сколько изображений усредняется в один "
                               "градиент перед шагом оптимизатора. 0 (по умолчанию) -- full-batch, "
                               "т.е. весь датасет как одна партия (самое стабильное обучение на "
                               "малых датасетах ~10-50 изображений). Без батчинга (как раньше, "
                               "градиент по одному изображению) обучение очень шумное при "
                               "разнородном датасете -- сеть 'мечется' между образцами вместо "
                               "схождения к общему признаку")

    p_infer = sub.add_parser("infer", help="прогон сети на изображении -> маска 0..255")
    p_infer.add_argument("--model", required=True, help="путь к весам (.pkl, из train)")
    p_infer.add_argument("--image", required=True, help="путь к входному изображению")
    p_infer.add_argument("--out", default="mask.png", help="путь для сохранения маски")
    p_infer.add_argument("--gpu", action="store_true", help="использовать torch + CUDA вместо numpy")
    p_infer.add_argument("--overlay", default=None, metavar="PATH",
                          help="дополнительно сохранить исходное фото с маской, наложенной полупрозрачным "
                               "красным -- удобно для быстрой визуальной проверки 'правильная ли область'")

    sub.add_parser("selftest", help="проверка ручного backward численным градиентом")

    args = parser.parse_args()

    if args.cmd == "train":
        layers = parse_layers_spec(args.layers)
        input_size = args.input_size if args.input_size and args.input_size > 0 else None
        train(
            data_dir=args.data, epochs=args.epochs, lr=args.lr, layers=layers,
            seed=args.seed, out_path=args.out, log_every=args.log_every,
            use_gpu=args.gpu, pos_weight=args.pos_weight, clip_norm=args.clip_norm,
            input_size=input_size, batch_size=args.batch_size,
        )
    elif args.cmd == "infer":
        mask_uint8, img_rgb = segment_image(args.model, args.image, use_gpu=args.gpu)
        cv2.imwrite(args.out, mask_uint8)
        print(f"Маска сохранена: {args.out}  shape={mask_uint8.shape}  dtype={mask_uint8.dtype}")
        print(f"min={mask_uint8.min()} max={mask_uint8.max()} mean={mask_uint8.mean():.2f}")

        if args.overlay:
            overlay_rgb = make_overlay(img_rgb, mask_uint8)
            overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(args.overlay, overlay_bgr)
            print(f"Overlay сохранен: {args.overlay}")
    elif args.cmd == "selftest":
        selftest()


if __name__ == "__main__":
    main()
