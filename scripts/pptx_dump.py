"""Печать текста слайдов pptx: фигуры, таблицы, вложенные группы.

Запуск: python scripts/pptx_dump.py presentation.pptx [ещё файлы]
"""
import sys
from pathlib import Path

from pptx import Presentation

NUMBERS = (
    '0.8547', '0.8582', '0.8360', '0.8699', '0.8712', '0.6194', '0.2518',
    '0.6839', '0.7559', '0.7608', '0.1104', '0.1076', '0.0339', '0.0222',
    '0.1121', '0.9292', '0.8756', '287', '260', '367', '602', '1.0',
)

GROUP = 6  # MSO_SHAPE_TYPE.GROUP


def flat_text(shapes):
    """Текст всех фигур, таблиц и групп в порядке обхода."""
    out = []
    for sh in shapes:
        if getattr(sh, 'shape_type', None) == GROUP and hasattr(sh, 'shapes'):
            out += flat_text(sh.shapes)
            continue
        if getattr(sh, 'has_text_frame', False):
            t = ' '.join(sh.text_frame.text.split())
            if t:
                out.append(t)
        if getattr(sh, 'has_table', False):
            for row in sh.table.rows:
                for cell in row.cells:
                    t = ' '.join(cell.text.split())
                    if t:
                        out.append(t)
    return out


def show(path_str):
    path = Path(path_str)
    if not path.exists():
        print(f'{path_str:<34} НЕТ ФАЙЛА')
        return
    prs = Presentation(path)
    print(f'=== {path_str}  слайдов {len(prs.slides)}  '
          f'{path.stat().st_size // 1024} КБ')
    for i, slide in enumerate(prs.slides, 1):
        text = ' '.join(flat_text(slide.shapes))
        found = [n for n in NUMBERS if n in text]
        print(f'--- слайд {i:>2}  символов {len(text):>4}  числа: {found}')
        print(f'    {text[:500]}')


if __name__ == '__main__':
    for p in (sys.argv[1:] or ['presentation.pptx']):
        show(p)
