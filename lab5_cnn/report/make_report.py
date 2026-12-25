"""Собирает отчёт Word из таблиц и рисунков выполненного ноутбука."""
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
T = json.loads((HERE / 'tables.json').read_text(encoding='utf-8'))
REFERENCE = HERE.parents[1] / 'lab4_mlp' / 'report' / 'Отчёт_лаба4_многослойный_перцептрон.docx'
doc = Document(REFERENCE)

# Сохраняем стили и параметры страницы предыдущей работы.
for child in list(doc._element.body):
    if child.tag != qn('w:sectPr'):
        doc._element.body.remove(child)
for relation_id, relation in list(doc.part.rels.items()):
    if relation.reltype.endswith('/image'):
        doc.part.drop_rel(relation_id)

doc.core_properties.title = 'Свёрточные нейронные сети для классификации изображений'
doc.core_properties.subject = 'Лабораторная работа № 5'
doc.core_properties.author = ''
doc.core_properties.last_modified_by = ''

normal = doc.styles['Normal']
heading_style = next(style for style in doc.styles if style.style_id == 'Heading1')
title_style = doc.styles['Title']
for style, size in [(normal, 12), (heading_style, 15), (title_style, 16)]:
    style.font.name = 'Times New Roman'
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor(0, 0, 0)
    borders = style.element.xpath('./w:pPr/w:pBdr')
    for border in borders:
        border.getparent().remove(border)
title_style.font.bold = True
title_style.font.underline = False


def p(text='', align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, bold=False, after=6):
    para = doc.add_paragraph(style=normal)
    para.alignment = align
    para.paragraph_format.space_after = Pt(after)
    para.paragraph_format.widow_control = True
    run = para.add_run(text)
    run.bold = bold
    if size is not None:
        run.font.size = Pt(size)
    return para


def heading(text, new_page=False):
    para = doc.add_paragraph(text, style=heading_style)
    para.paragraph_format.page_break_before = new_page
    return para


def figure(name, caption, width=16):
    para = p(align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
    para.paragraph_format.keep_with_next = True
    picture = para.add_run().add_picture(str(HERE / 'figures' / name), width=Cm(width))
    picture._inline.docPr.set('descr', caption)
    p(caption, align=WD_ALIGN_PARAGRAPH.CENTER, size=10, after=8).runs[0].italic = True


def table(headers, rows, widths, caption):
    label = p(caption, align=WD_ALIGN_PARAGRAPH.CENTER, size=10, after=4)
    label.paragraph_format.keep_with_next = True
    tab = doc.add_table(rows=1, cols=len(headers))
    tab.alignment = WD_TABLE_ALIGNMENT.CENTER
    tab.autofit = False
    for col, width in zip(tab.columns, widths):
        col.width = Cm(width)

    borders = OxmlElement('w:tblBorders')
    for edge in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']:
        border = OxmlElement('w:' + edge)
        border.set(qn('w:val'), 'single')
        border.set(qn('w:sz'), '4')
        border.set(qn('w:color'), 'D9D9D9')
        borders.append(border)
    tab._tbl.tblPr.append(borders)

    for i, values in enumerate([headers, *rows]):
        row = tab.rows[0] if i == 0 else tab.add_row()
        properties = row._tr.get_or_add_trPr()
        properties.append(OxmlElement('w:cantSplit'))
        if i == 0:
            properties.append(OxmlElement('w:tblHeader'))
        for j, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = Cm(widths[j])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if i == 0:
                shade = OxmlElement('w:shd')
                shade.set(qn('w:fill'), 'E8EEF7')
                cell._tc.get_or_add_tcPr().append(shade)
            para = cell.paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            para.paragraph_format.space_before = Pt(3)
            para.paragraph_format.space_after = Pt(3)
            para.paragraph_format.line_spacing = 1.0
            run = para.add_run(str(value))
            run.font.size = Pt(10)
            run.bold = i == 0 or values[0] == T['best']


def number(value, digits=2):
    return f'{value:.{digits}f}'.replace('.', ',')


def pct(value):
    return number(100 * value) + '\u00a0%'


def final_val(name):
    return T['results'][name]['history'][-1]['val']['accuracy']


best = T['best']
cfg = T['configs'][best]
result = T['results'][best]
epoch = result['threshold_epoch']
test = T['test']
correct = sum(row[i] for i, row in enumerate(T['confusion']))
total = T['sizes']['test']
best_recall = max(range(10), key=T['recall'].__getitem__)
worst_recall = min(range(10), key=T['recall'].__getitem__)
center = WD_ALIGN_PARAGRAPH.CENTER
right = WD_ALIGN_PARAGRAPH.RIGHT

# 1. Титульный лист.
p('Новосибирский государственный университет', center, 13, after=0)
p('Курс «Машинное обучение. Нейронные сети»', center, after=115)
p('ОТЧЁТ', center, 16, bold=True, after=10)
p('по лабораторной работе № 5', center, 14, after=10)
title = doc.add_paragraph('Свёрточные нейронные сети\nКлассификация изображений', style=title_style)
title.alignment = center
p('Задание 5', center, after=120)
p('Выполнил ______________________', right, after=8)
p('Группа ______________', right, after=8)
p('Преподаватель А. В. Пролубников', right, after=8)
p(after=80)
p('Новосибирск 2026', center)

# 2. Постановка, теория и данные.
heading('1 Постановка задачи и теория', new_page=True)
p('Цель работы — реализовать свёрточную сеть с двумя типами блоков, подобрать гиперпараметры '
  'для классификации рукописных цифр и оценить число эпох, достаточное для accuracy не ниже 90 %.')
p('Свёрточный слой применяет один и тот же набор весов во всех положениях фильтра. '
  'Каждый фильтр формирует отдельную карту признаков. ReLU оставляет положительные значения '
  'и обнуляет отрицательные. MaxPool выбирает максимум в каждом окне и уменьшает размер карты.')
p('При размере карты L, размере ядра k, шаге s, дополнении p и единичной дилатации '
  'размер после операции равен ⌊(L + 2p − k) / s⌋ + 1. Для MaxPool используем p = 0.')
p('После свёрточных блоков карты разворачиваются в вектор. Линейный слой возвращает '
  '10 логитов, по наибольшему выбирается класс. Кросс-энтропия для объекта равна −ln pᵧ, '
  'где pᵧ — вероятность правильного класса после softmax. Градиент вычисляется обратным '
  'распространением, веса обновляются оптимизатором Adam.')
heading('2 Данные и разбиение')
p('MNIST содержит полутоновые изображения цифр от 0 до 9 размером 28 × 28. '
  'Интенсивности делим на 255. Из официальной обучающей части выделяем 50 000 изображений '
  f'для обучения и 10 000 для валидации случайной перестановкой (seed = {T["seed"]}). '
  'Официальные 10 000 тестовых изображений оставляем для итоговой проверки.')
figure('fig1_data.png', 'Рис. 1. По одному примеру каждого класса из обучающей выборки', 13.7)

# 3. Архитектуры и таблица перебора.
heading('3 Архитектуры и сравнение гиперпараметров', new_page=True)
p('Блок А состоит из Conv2d → ReLU → MaxPool2d. В блоке Б перед MaxPool2d стоят две '
  'пары Conv2d → ReLU. В первом блоке 8 выходных каналов, во втором 16. Шаг свёртки в '
  'таблице относится к первой свёртке каждого блока. Вторая свёртка блока Б имеет шаг 1. '
  'Дополнение каждой свёртки равно половине размера нечётного ядра с округлением вниз.')
p(f'Все модели обучались по {T["epochs"]} эпох с одинаковым порядком батчей по '
  f'{T["batch_size"]} изображений. У каждого варианта менялся один параметр базы. '
  'Конфигурации сравнивались по accuracy на валидации после пятой эпохи. При равенстве '
  'предпочтение отдавалось модели с меньшим числом параметров, затем более ранней в списке.')

rows = []
for name, config in T['configs'].items():
    row_result = T['results'][name]
    rows.append((
        name, '–'.join(config['block'] * config['blocks']), f'{config["lr"]:g}'.replace('.', ','),
        f'{config["conv_kernel"]}/{config["conv_stride"]}',
        f'{config["pool_kernel"]}/{config["pool_stride"]}',
        row_result['params'], pct(final_val(name)), row_result['threshold_epoch'] or '—',
    ))
table(
    ('Вариант', 'Блоки', 'LR', 'Conv k/s', 'Pool k/s', 'Параметры', 'Accuracy', 'Эпоха ≥90 %'),
    rows, (3.0, 1.35, 1.55, 1.75, 1.75, 2.0, 2.3, 2.3),
    'Таблица 1. Сравнение на валидации. k — размер окна, s — шаг',
)
p(after=0)
delta = 100 * (final_val(best) - final_val('База'))
comparison = f'Прирост относительно базы составил {number(delta)}\u00a0п.\u00a0п.' if delta else ''
p(f'Выбран вариант «{best}» с accuracy {pct(final_val(best))}. {comparison} '
  f'Замена А–А на Б–Б при прочих равных дала {pct(final_val("Блок Б"))}. '
  f'При увеличении шага свёртки до 2 получено {pct(final_val("Шаг свёртки 2"))}.')

# 4. Динамика обучения и тестовая оценка.
heading('4 Динамика обучения и оценка на тесте', new_page=True)
figure('fig2_comparison.png', 'Рис. 2. Accuracy на валидации по эпохам для девяти конфигураций', 16)
p(f'У выбранной сети {result["params"]} обучаемых параметров. '
  f'Размеры карт (C × H × W) по ходу вычислений — '
  f'{" → ".join(" × ".join(map(str, shape)) for shape in T["shapes"])}. '
  'Линейный слой переводит развёрнутые карты в 10 логитов.')
figure('fig3_learning.png', 'Рис. 3. Кросс-энтропия и accuracy выбранной сети', 16)
p('Обучающие метрики усреднены по батчам по ходу обновления весов. '
  'Валидационные метрики вычислены в конце эпохи с зафиксированными весами.')
if epoch is not None:
    val_at_threshold = result['history'][epoch - 1]['val']['accuracy']
    p(f'Первая эпоха с accuracy не ниже 90 % на валидации — {epoch} '
      f'({pct(val_at_threshold)}). С теми же весами на официальном тесте получено '
      f'{pct(T["threshold_test"]["accuracy"])}.')
else:
    p(f'За {T["epochs"]} эпох выбранная сеть не достигла 90 % на валидации.')
p(f'После {T["epochs"]} эпох тестовая accuracy составила {pct(test["accuracy"])} '
  f'({correct} из {total} верных ответов), кросс-энтропия — {number(test["loss"], 4)}.')

# 5. Ошибки и выводы.
heading('5 Анализ ошибок и выводы', new_page=True)
figure('fig4_confusion.png', 'Рис. 4. Матрица ошибок на тестовой выборке после пятой эпохи', 10.5)
figure('fig5_errors.png', 'Рис. 5. Примеры ошибок в формате «истинная → предсказанная цифра»', 13.0)
i, j, count = T['common_errors'][0]
p(f'Из {total} тестовых изображений модель ошиблась на {total - correct}. '
  f'Чаще всего она предсказывала {j} вместо {i} ({count} случаев). '
  f'Наибольшая полнота у цифры {best_recall} ({pct(T["recall"][best_recall])}), '
  f'наименьшая у цифры {worst_recall} ({pct(T["recall"][worst_recall])}).')
block_sequence = '–'.join(cfg['block'] * cfg['blocks'])
p(f'Лучший из девяти проверенных вариантов — {block_sequence} с LR '
  f'{str(cfg["lr"]).replace(".", ",")}, свёрткой {cfg["conv_kernel"]} × {cfg["conv_kernel"]} '
  f'с шагом {cfg["conv_stride"]} и MaxPool {cfg["pool_kernel"]} × {cfg["pool_kernel"]} '
  f'с шагом {cfg["pool_stride"]}. Подбор и оценка числа эпох относятся к одному разбиению '
  'и одной инициализации. Совместное изменение нескольких параметров не исследовалось.')
p('Источники', bold=True, after=3)
p('А. В. Пролубников. Машинное обучение. Нейронные сети. НГУ, 2025. §§ 5.4–5.5.\n'
  'Задание 5 по курсу «Машинное обучение. Нейронные сети».\n'
  'Документация PyTorch и torchvision для Conv2d, MaxPool2d и MNIST.',
  align=WD_ALIGN_PARAGRAPH.LEFT, size=10, after=0)

path = HERE / 'Отчёт_лаба5_свёрточные_нейронные_сети.docx'
doc.save(path)
print(path)
