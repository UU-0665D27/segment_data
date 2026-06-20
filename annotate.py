"""
annotate.py

Инструмент разметки изображений для сегментации.

Человек размечает несколько объектов произвольной формы на одном
изображении -- каждый объект задается полигоном (списком точек по порядку).

Запуск:
    python annotate.py                  -- разметить все изображения без
                                            json в текущей директории
    python annotate.py ./dataset        -- то же самое для указанной директории
    python annotate.py image.jpg        -- разметить конкретный файл
                                            (даже если json уже есть)

При запуске на директории скрипт находит все изображения (.png/.jpg/.jpeg/.bmp),
для которых еще нет файла <имя>.json, и открывает их по очереди одно за другим.

Управление:
    ЛКМ          -- добавить точку в текущий полигон
    Enter        -- закончить текущий полигон, начать новый
    Z            -- отменить последнюю точку текущего полигона
    R            -- сбросить (удалить) текущий незаконченный полигон
    Backspace    -- удалить последний ЗАКОНЧЕННЫЙ полигон
    S            -- сохранить разметку в JSON, перейти к следующему изображению
    Q            -- пропустить текущее изображение без сохранения, перейти к следующему
    Esc          -- прервать всю разметку (выйти из программы)

Формат сохраняемого JSON:

{
  "image": "path/to/image.png",
  "width": 640,
  "height": 480,
  "polygons": [
    {"points": [[x1, y1], [x2, y2], ...]},
    {"points": [[x1, y1], [x2, y2], ...]}
  ]
}

Точки внутри каждого полигона хранятся в порядке, в котором их
поставил человек (это и есть "массив точек по порядку" фигуры
произвольной формы).
"""

from __future__ import annotations
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np


WINDOW_NAME = "annotate"
POINT_RADIUS = 3
LINE_THICKNESS = 1
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


class Annotator:
    def __init__(self, image_path: str, out_path: str | None = None):
        self.image_path = image_path
        self.image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if self.image is None:
            raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

        self.h, self.w = self.image.shape[:2]

        if out_path is None:
            base, _ = os.path.splitext(image_path)
            out_path = base + ".json"
        self.out_path = out_path

        # завершенные полигоны: list[list[[x, y], ...]]
        self.polygons: list[list[list[int]]] = []
        # точки текущего (еще не завершенного) полигона
        self.current: list[list[int]] = []

    # --- callbacks ---

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.current.append([int(x), int(y)])

    def _render(self) -> np.ndarray:
        canvas = self.image.copy()

        # уже завершенные полигоны -- зеленым
        for poly in self.polygons:
            pts = np.array(poly, dtype=np.int32)
            if len(pts) >= 2:
                cv2.polylines(canvas, [pts], isClosed=True, color=(0, 200, 0), thickness=LINE_THICKNESS)
            for (px, py) in pts:
                cv2.circle(canvas, (px, py), POINT_RADIUS, (0, 200, 0), -1)

        # текущий незавершенный полигон -- желтым
        if self.current:
            pts = np.array(self.current, dtype=np.int32)
            if len(pts) >= 2:
                cv2.polylines(canvas, [pts], isClosed=False, color=(0, 220, 255), thickness=LINE_THICKNESS)
            for (px, py) in pts:
                cv2.circle(canvas, (px, py), POINT_RADIUS, (0, 220, 255), -1)

        # подсказка по управлению
        hint = "LMB:point  Enter:finish poly  Z:undo  R:reset cur  BkSp:del last poly  S:save+next  Q:skip  Esc:quit all"
        cv2.putText(canvas, hint, (8, self.h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        status = f"polygons: {len(self.polygons)}  current points: {len(self.current)}"
        cv2.putText(canvas, status, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        return canvas

    def _finish_current_polygon(self):
        if len(self.current) >= 3:
            self.polygons.append(self.current)
        elif len(self.current) > 0:
            print(f"Полигон отброшен: нужно минимум 3 точки, получено {len(self.current)}")
        self.current = []

    def _save(self):
        data = {
            "image": os.path.abspath(self.image_path),
            "width": self.w,
            "height": self.h,
            "polygons": [{"points": poly} for poly in self.polygons],
        }
        with open(self.out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Сохранено: {self.out_path} ({len(self.polygons)} полигонов)")

    def run(self) -> str:
        """
        Возвращает статус обработки текущего изображения:
            "saved"    -- разметка сохранена (S)
            "skipped"  -- текущее изображение пропущено без сохранения (Q)
            "quit_all" -- прервать всю серию разметки (Esc)
        """
        cv2.namedWindow(WINDOW_NAME)
        cv2.setMouseCallback(WINDOW_NAME, self._on_mouse)

        print(f"Разметка: {self.image_path}  ({self.w}x{self.h})")

        while True:
            canvas = self._render()
            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKey(20) & 0xFF

            if key in (13, 10):  # Enter
                self._finish_current_polygon()
            elif key in (ord("z"), ord("Z")):
                if self.current:
                    self.current.pop()
            elif key in (ord("r"), ord("R")):
                self.current = []
            elif key == 8:  # Backspace
                if self.polygons:
                    removed = self.polygons.pop()
                    print(f"Удален полигон из {len(removed)} точек")
            elif key in (ord("s"), ord("S")):
                self._finish_current_polygon()
                self._save()
                cv2.destroyAllWindows()
                return "saved"
            elif key in (ord("q"), ord("Q")):
                print("Пропущено без сохранения")
                cv2.destroyAllWindows()
                return "skipped"
            elif key == 27:  # Esc
                print("Прерывание разметки")
                cv2.destroyAllWindows()
                return "quit_all"


def find_unannotated_images(path: str) -> list[str]:
    """
    path -- файл или директория.

    Если path -- файл изображения: возвращает [path], даже если json уже есть
    (явно указанный файл размечается всегда).

    Если path -- директория: возвращает все изображения с поддерживаемым
    расширением, для которых НЕТ файла <имя>.json, в отсортированном порядке.
    """
    if os.path.isfile(path):
        return [path]

    if not os.path.isdir(path):
        raise FileNotFoundError(f"Не найден файл или директория: {path}")

    images = []
    for ext in IMAGE_EXTS:
        images.extend(glob.glob(os.path.join(path, f"*{ext}")))
        images.extend(glob.glob(os.path.join(path, f"*{ext.upper()}")))

    todo = []
    for img_path in sorted(set(images)):
        json_path = os.path.splitext(img_path)[0] + ".json"
        if not os.path.exists(json_path):
            todo.append(img_path)
    return todo


def main():
    parser = argparse.ArgumentParser(
        description="Разметка изображений полигонами для сегментации. "
                     "Если указана директория -- обрабатывает все изображения без существующего .json"
    )
    parser.add_argument("path", nargs="?", default=".", help="файл изображения или директория (по умолчанию: .)")
    parser.add_argument("-o", "--output", default=None,
                         help="путь к выходному JSON (только при разметке одного файла)")
    args = parser.parse_args()

    todo = find_unannotated_images(args.path)

    if not todo:
        print(f"Нет изображений без разметки в: {args.path}")
        return

    print(f"Найдено изображений без разметки: {len(todo)}")
    print("LMB - точка, Enter - завершить полигон, Z - undo, R - сброс текущего,")
    print("Backspace - удалить последний полигон, S - сохранить и перейти к следующему,")
    print("Q - пропустить текущее изображение, Esc - прервать всю разметку")
    print()

    saved, skipped = 0, 0
    for i, image_path in enumerate(todo, start=1):
        print(f"[{i}/{len(todo)}] {image_path}")
        out_path = args.output if (args.output and len(todo) == 1) else None

        annotator = Annotator(image_path, out_path)
        status = annotator.run()

        if status == "saved":
            saved += 1
        elif status == "skipped":
            skipped += 1
        elif status == "quit_all":
            break

    print(f"\nИтог: сохранено {saved}, пропущено {skipped} из {len(todo)}")


if __name__ == "__main__":
    main()
