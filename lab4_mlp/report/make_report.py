# -*- coding: utf-8 -*-
"""Отчёт лабораторной 4 из tables.json и рисунков, которые создаёт ноутбук.

Для сборки требуется python-docx. Вычислительная часть лабораторной его не требует.
"""
import json
from pathlib import Path
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
T = json.loads((HERE / 'tables.json').read_text(encoding='utf-8'))
REFERENCE = HERE.parents[1] / 'lab2_polyreg' / 'report' / 'Отчёт_лаба2_полиномиальная_регрессия.docx'
# Оформление взято из предыдущего отчёта: A4, Times New Roman 12,
# поля 2/2/2,5/1,5 см, заголовки 15/13, голубая шапка таблиц.
# Копируем стили и геометрию исходного документа, заменяя его содержательную часть.
doc = Document(REFERENCE)
body = doc._element.body
for child in list(body):
    if child.tag != qn('w:sectPr'):
        body.remove(child)

if 'Normal' not in doc.styles:
    doc.styles.add_style('Normal', WD_STYLE_TYPE.PARAGRAPH)
normal = doc.styles['Normal']
normal.font.name = 'Times New Roman'
normal.font.size = Pt(12)
normal.font.color.rgb = RGBColor(0,0,0)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.15
for name, size in [('Title', 16), ('Heading 1', 15), ('Heading 2', 13)]:
    # В исходном JS-отчёте два определения Heading1/Heading2 и имена с заглавной буквы.
    # python-docx нормализует отображаемые имена; выбираем реальные style_id.
    style_id = name.replace(' ', '')
    for style in [s for s in doc.styles if s.style_id == style_id]:
        style.font.name = 'Times New Roman'
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0,0,0)
        style.font.bold = True
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = Pt(10)
        style.paragraph_format.space_after = Pt(7)
HEADING = next(s for s in doc.styles if s.style_id == 'Heading1')
NEXT_PAGE = False


def p(text='', center=False, size=None, bold=False, after=6):
    para = doc.add_paragraph(style='Normal')
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.JUSTIFY
    para.paragraph_format.space_after = Pt(after)
    para.paragraph_format.widow_control = True
    run = para.add_run(text)
    run.bold = bold
    if size:
        run.font.size = Pt(size)
    return para


def heading(text):
    global NEXT_PAGE
    para = doc.add_paragraph(text, style=HEADING)
    if NEXT_PAGE:
        para.paragraph_format.page_break_before = True
        NEXT_PAGE = False
    return para


def page():
    # Отдельный абзац с разрывом может сам вытесниться на пустую страницу.
    # Разрыв перед следующим заголовком не создаёт пустого абзаца.
    global NEXT_PAGE
    NEXT_PAGE = True


def figure(name, caption, width=16):
    para = p('', center=True, after=2)
    para.paragraph_format.keep_with_next = True
    para.add_run().add_picture(str(HERE / 'figures' / name), width=Cm(width))
    cap = p(caption, center=True, size=10, after=8)
    cap.runs[0].italic = True


def table(headers, rows, widths, caption):
    cap = p(caption, center=True, size=10, after=4)
    cap.paragraph_format.keep_with_next = True
    tab = doc.add_table(rows=1, cols=len(headers))
    tab.alignment = WD_TABLE_ALIGNMENT.CENTER
    tab.autofit = False
    for col, width in zip(tab.columns, widths):
        col.width = Cm(width)
    borders = OxmlElement('w:tblBorders')
    for edge in ['top','left','bottom','right','insideH','insideV']:
        element = OxmlElement('w:'+edge)
        for key, val in [('val','single'),('sz','4'),('color','D9D9D9')]:
            element.set(qn('w:'+key), val)
        borders.append(element)
    tab._tbl.tblPr.append(borders)
    for i, data in enumerate([headers] + rows):
        row = tab.rows[0] if i == 0 else tab.add_row()
        no_split = OxmlElement('w:cantSplit'); row._tr.get_or_add_trPr().append(no_split)
        if i == 0:
            repeated = OxmlElement('w:tblHeader'); row._tr.get_or_add_trPr().append(repeated)
        for j, (cell, value) in enumerate(zip(row.cells, data)):
            cell.width = Cm(widths[j])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            pr = cell._tc.get_or_add_tcPr()
            margins = OxmlElement('w:tcMar')
            for edge in ['top','bottom','left','right']:
                item = OxmlElement('w:'+edge)
                item.set(qn('w:w'),'65' if edge in ['top','bottom'] else '80')
                item.set(qn('w:type'),'dxa'); margins.append(item)
            pr.append(margins)
            if i == 0:
                shade = OxmlElement('w:shd'); shade.set(qn('w:fill'),'E8EEF7'); pr.append(shade)
            para = cell.paragraphs[0]
            para.style = normal
            para.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            para.paragraph_format.space_after = Pt(1)
            para.paragraph_format.line_spacing = 1.0
            run = para.add_run(str(value)); run.font.size = Pt(10); run.bold = i == 0
    p('', after=2)


def formula(text):
    para = p(text, center=True, after=6)
    para.runs[0].italic = True
    return para


def c(x, n=3):
    # число с запятой
    return f'{x:.{n}f}'.replace('.', ',')


F = list(T['sigma'])                     # названия функций
LABEL = {'cos 2πx': 'y = cos 2πx', '5x³+x²+5': 'y = 5x³ + x² + 5', 'x·sin 2πx': 'y = x·sin 2πx'}
ARCHS = T['archs']
BEST = T['best']

# 1. Титульный лист.
p('Новосибирский государственный университет', center=True, size=13, after=0)
p('Курс «Машинное обучение. Нейронные сети»', center=True, after=115)
p('ОТЧЁТ', center=True, size=16, bold=True, after=10)
p('по лабораторной работе № 4', center=True, size=14, after=10)
title = doc.add_paragraph('Многослойный перцептрон\nдля решения задачи регрессии', style='Title')
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
p('Задание 11 на страницах 115–116 учебного пособия', center=True, after=120)
for text in ['Выполнил ______________________', 'Группа ______________', 'Преподаватель А. В. Пролубников']:
    para = p(text, after=8); para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
p('', after=80)
p('Новосибирск 2026', center=True)
page()

# 2. Постановка и теория.
heading('1 Постановка задачи и теория')
p('Задание 11: реализовать восстановление функциональной зависимости с помощью многослойного '
  'перцептрона с одним и двумя слоями и количеством скрытых узлов в каждом из слоёв от одного до трёх; '
  'восстанавливаемые зависимости y = cos(2πx), y = 5x³ + x² + 5, y = x·sin(2πx), x ∈ [0, 1]; '
  'ошибку измерения моделировать нормально распределённой случайной величиной и с помощью '
  'кросс-валидации определить наилучшее количество слоёв и скрытых узлов в них.')
p('Многослойный перцептрон (раздел 5.2 пособия) в каждом слое вычисляет линейные комбинации выходов '
  'предыдущего слоя и применяет к ним дифференцируемую функцию активации:')
formula('a_j = w_j0 + Σ_i w_ji z_i,        z_j = h(a_j).        (4), (5)')
p('Слоями считаются скрытые слои; входной слой не учитывается. Для регрессии выход сети линеен: '
  'f̃(w, x) = a₁ последнего узла. Сеть с одним скрытым слоем из M₁ нейронов задаёт функцию')
formula('f̃(w, x) = w₀ + Σ_{j=1..M₁} w_j · tanh(w_j1 x + w_j0),')
p('то есть сумму M₁ плавных «ступенек». В качестве h взят гиперболический тангенс: '
  'его производная выражается через сам тангенс, h′(a) = 1 − tanh²(a).')
p('Обучение минимизирует функцию ошибки (10) градиентным спуском (11):')
formula('E(w) = ½ Σ_n (f̃(w, x⁽ⁿ⁾) − y⁽ⁿ⁾)²,        w ← w − η ∇E(w).')
p('Так как E(w) имеет много локальных минимумов, выполняется T этапов обучения со случайными '
  'начальными весами и выбирается этап с наименьшей ошибкой (раздел 5.4). Градиент вычисляется '
  'методом обратного распространения ошибки (5.5.2): после прямого прохода для выходного узла '
  'δ = f̃ − y, для скрытых узлов от последнего слоя к первому')
formula('δ_j = h′(a_j) Σ_k δ_k w_jk,        ∂E_n/∂w_ij = δ_j z_i.        (17), (15)')
p('Правильность реализации проверяется центральными разностями '
  '(E(w_i + h) − E(w_i − h)) / 2h (раздел 5.5.1). Архитектура выбирается K-кратной '
  'кросс-валидацией (раздел 4.6): выборка делится на K частей, сеть K раз обучается на K − 1 частях '
  'и проверяется на оставшейся; выбирается архитектура с наименьшей средней ошибкой.')
page()

# 3. Данные и схема.
heading('2 Данные и схема эксперимента')
p('Значения x выбираются равномерно на [0, 1], y = f(x) + ε, ε ~ N(0, σ²). Стандартное отклонение '
  'шума σ равно 10 % размаха функции на [0, 1], чтобы шум был одинаково заметен для функций разного '
  'масштаба. Для каждой функции создаются обучающая выборка из 30 точек и тестовая из 500 точек; '
  'тестовая выборка не участвует ни в обучении, ни в выборе архитектуры.')
figure('fig1_data.png', 'Рисунок 1. Восстанавливаемые функции, обучающие и тестовые выборки', 16)
table(['Функция', 'Размах на [0, 1]', 'σ шума'],
      [[LABEL[f], c(T['sigma'][f] / 0.1), c(T['sigma'][f], 4)] for f in F],
      [5.5, 4, 3], 'Таблица 1. Уровень шума')
p('Исследуются 12 архитектур: один скрытый слой из 1, 2, 3 нейронов и два скрытых слоя со всеми '
  'парами (M₁, M₂), M₁, M₂ ∈ {1, 2, 3}. Запись «2-3» означает два нейрона в первом скрытом слое и три '
  'во втором. Число параметров (весов и смещений) — от 4 у сети «1» до 22 у сети «3-3».')
table(['Параметр', 'Значение'], [
    ['Активация скрытых узлов / выхода', 'tanh / линейная'],
    ['Коэффициент обучения η', '0,3'],
    ['Шагов градиентного спуска на этапе', '5000 (по всей обучающей выборке)'],
    ['Этапов обучения T', '5 (выбирается этап с наименьшей ошибкой на обучающих точках)'],
    ['Масштабирование', 'x → 2x − 1; y стандартизуется по обучающей части'],
    ['Кросс-валидация', '5 частей по 6 точек, одно разбиение для всех архитектур'],
    ['Мера качества', 'RMSE = √(2E/N); идеальная тестовая ошибка ≈ σ'],
], [6.5, 9.5], 'Таблица 2. Параметры обучения')
p('Масштабирование не меняет класс функций, задаваемых сетью, но позволяет использовать один '
  'коэффициент обучения для функций с разными значениями. Критерий остановки E ≤ δ не используется: '
  'при шуме ошибка не опускается ниже уровня шума, поэтому выполняются все шаги. Градиент берётся от '
  'средней ошибки E/N, что соответствует шагу η/N в формуле (11).')
page()

# 4. Реализация и проверка.
heading('3 Реализация и проверка обучения')
p('Сеть реализована на NumPy: прямой проход по формулам (4), (5), обратный — по формулам (15), (17). '
  'Несколько независимых сетей одной архитектуры (этапы обучения, части кросс-валидации, разные '
  'выборки) обучаются одновременно: первая ось массивов весов — номер сети.')
table(['Архитектура', 'Параметров', 'max |разность градиентов|', 'max относит. отклонение'],
      [[g['arch'], g['n'], f"{g['abs']:.1e}", f"{g['rel']:.1e}"] for g in T['gradcheck']],
      [3.5, 3, 5, 4.5], 'Таблица 3. Сравнение градиента обратного распространения с центральными разностями')
p('Градиент обратного распространения совпадает с разностной оценкой с точностью до погрешности самих '
  'разностей — реализация верна.')
figure('fig2_stages.png', 'Рисунок 2. Десять этапов обучения сети 2-2 для y = x·sin 2πx', 16)
dm = T['demo_final']
p(f'На рисунке 2 большинство этапов приходит к ошибке {c(min(dm))}–{c(sorted(dm)[-2])}, но один этап '
  f'останавливается в локальном минимуме с ошибкой {c(max(dm))}: его кривая не поднимается на правом краю. '
  'Выбор лучшего из нескольких этапов отбрасывает такие неудачи.')
page()

# 5. Сравнение архитектур.
heading('4 Сравнение архитектур')
rows = []
for a in ARCHS:
    row = [a, T['params'][a]]
    for f in F:
        r = T['full'][f][a]
        row += [c(r['test']), c(r['dev'])]
    rows.append(row)
table(['Сеть', 'Парам.', 'cos: тест', 'cos: откл.', 'куб.: тест', 'куб.: откл.', 'x·sin: тест', 'x·sin: откл.'],
      rows, [1.4, 1.8, 2.1, 2.1, 2.1, 2.1, 2.1, 2.1],
      'Таблица 4. RMSE на тестовой выборке и отклонение от истинной функции (обучение на 30 точках)')
p('σ шума: 0,2 для cos 2πx, 0,6 для 5x³ + x² + 5, 0,106 для x·sin 2πx. «Откл.» — RMSE разности '
  'ответа сети и истинной функции на сетке из 400 точек.')
figure('fig3_archs.png', 'Рисунок 3. Ответы сетей разных архитектур (красные) и истинные функции (зелёные)', 16)
fc, fq, fs = T['full']['cos 2πx'], T['full']['5x³+x²+5'], T['full']['x·sin 2πx']
p(f'Сети «1» и «1-1» строят только монотонные функции: при одном нейроне в первом слое всё дальнейшее — '
  f'монотонное преобразование одной «ступеньки». Поэтому для cos 2πx их тестовая ошибка '
  f'{c(fc["1"]["test"])}, а у сети «2» — {c(fc["2"]["test"])}. Для x·sin 2πx ошибка снижается '
  f'{c(fs["1"]["test"])} → {c(fs["2"]["test"])} → {c(fs["3"]["test"])} при 1, 2, 3 нейронах. '
  f'Для монотонной функции 5x³ + x² + 5 лучшей оказалась простейшая сеть «1» ({c(fq["1"]["test"])}); '
  f'у сети «3-3» обучающая ошибка меньше ({c(fq["3-3"]["train"])} против {c(fq["1"]["train"])}), '
  f'а тестовая больше ({c(fq["3-3"]["test"])}) — признак переобучения.')
figure('fig4_neurons.png', 'Рисунок 4. Вклады трёх скрытых нейронов сети «3» и их сумма', 16)
p('Рисунок 4 показывает, как сеть с одним скрытым слоем складывает функцию из ступенек tanh: '
  'монотонной кубической функции достаточно одной заметной ступеньки, cos 2πx — двух (спуск и подъём), '
  'x·sin 2πx — трёх.')
page()

# 6. Кросс-валидация.
heading('5 Выбор архитектуры кросс-валидацией')
rows = []
for a in ARCHS:
    row = [a]
    for f in F:
        mark = ' ★' if a == BEST[f] else ''
        row += [c(T['cv'][f][a]['cv']) + mark, c(T['full'][f][a]['test'])]
    rows.append(row)
table(['Сеть', 'cos: CV', 'cos: тест', 'куб.: CV', 'куб.: тест', 'x·sin: CV', 'x·sin: тест'],
      rows, [1.6, 2.4, 2.3, 2.4, 2.3, 2.4, 2.3],
      'Таблица 5. RMSE пятикратной кросс-валидации и на тестовой выборке; ★ — выбор кросс-валидации')
figure('fig5_cv.png', 'Рисунок 5. Оценка кросс-валидации и тестовая ошибка для 12 архитектур', 16)
TEST_BEST = {f: min(ARCHS, key=lambda a: T['full'][f][a]['test']) for f in F}
same = [f for f in F if T['full'][f][BEST[f]]['test'] <= T['full'][f][TEST_BEST[f]]['test'] + 5e-4]
diff = [f for f in F if f not in same]
text = ('Кросс-валидация выбрала сети ' + ', '.join(f'«{BEST[f]}» для {LABEL[f]}' for f in F) + '. ')
if same:
    text += ('Для ' + ', '.join(LABEL[f] for f in same) + ' это архитектура с наименьшей тестовой ошибкой '
             '(с точностью до третьего знака), хотя тестовая выборка в выборе не использовалась. ')
for f in diff:
    b, t = BEST[f], TEST_BEST[f]
    rb, rt = T['full'][f][b]['test'], T['full'][f][t]['test']
    text += (f'Для {LABEL[f]} минимум тестовой ошибки у сети «{t}» ({c(rt)}), а выбранная «{b}» даёт {c(rb)} — '
             f'на {round(100 * (rb / rt - 1))} % больше; обе на уровне шума σ = {c(T["sigma"][f], 1)}. Их оценки '
             f'кросс-валидации почти равны ({c(T["cv"][f][b]["cv"])} и {c(T["cv"][f][t]["cv"])}), а RMSE отдельных '
             f'частей различаются примерно вдвое, поэтому выбор между ними практически случаен. ')
ratios = [T['sigma'][f] / T['full'][f][BEST[f]]['dev'] for f in F]
text += ('Отклонение выбранных сетей от истинных функций — ' + ', '.join(c(T['full'][f][BEST[f]]['dev']) for f in F)
         + f', то есть в {c(min(ratios), 1)}–{c(max(ratios), 1)} раза меньше σ.')
p(text)
figure('fig6_final.png', 'Рисунок 6. Сети, выбранные кросс-валидацией', 16)
page()

# 7. Устойчивость.
heading('6 Устойчивость выбора')
p('Эксперимент повторён на пяти новых обучающих выборках по 30 точек: для каждой выполнены '
  'кросс-валидация по 12 архитектурам и обучение всех сетей на полной выборке для проверки на новой '
  'тестовой выборке из 500 точек.')
rows = []
for f in F:
    st = T['stab'][f]; r = sorted(st['ratio'])
    best_mean = min(st['mean_test'], key=st['mean_test'].get)
    rows.append([LABEL[f], ', '.join(st['chosen']), f'{c(r[2])} / {c(r[-1])}',
                 f"{best_mean} ({c(st['mean_test'][best_mean])})"])
table(['Функция', 'Выбор CV на 5 выборках', 'Тест выбранной / лучший: медиана / худшее',
       'Лучшая по среднему тесту'], rows, [3.6, 4.6, 4.3, 3.5],
      'Таблица 6. Выбор архитектуры на пяти новых выборках')
figure('fig7_stability.png', 'Рисунок 7. Средняя тестовая ошибка по пяти выборкам и выборы кросс-валидации', 16)
p('Выбранная архитектура меняется от выборки к выборке, но всегда остаётся близкой к лучшей: '
  'проигрыш в тестовой ошибке — в медиане от 0 до 5,3 %, в худшем случае около 15 %. Монотонные сети '
  '«1» и «1-1» для cos 2πx и x·sin 2πx не выбирались ни разу. Различия между хорошими архитектурами '
  '(5–10 %) меньше разброса оценки по частям кросс-валидации при 30 точках, поэтому точный выбор '
  'неустойчив. Двухслойные сети преимуществ не дали, а из-за большего числа локальных минимумов иногда '
  'обучались хуже (сеть «2-1» для cos 2πx на одной из выборок).')
page()

# 8. Выводы.
heading('7 Выводы')
for text in [
    '1. Реализован многослойный перцептрон с одним и двумя скрытыми слоями (tanh, линейный выход), '
    'обратное распространение ошибки, проверенное центральными разностями, и обучение градиентным '
    'спуском в несколько этапов со случайными начальными весами.',
    '2. По пятикратной кросс-валидации выбраны архитектуры: y = cos 2πx — два скрытых слоя по 2 нейрона; '
    'y = 5x³ + x² + 5 — один слой из 1 нейрона; y = x·sin 2πx — один слой из 3 нейронов. Для двух последних '
    'функций это архитектуры с минимальной тестовой ошибкой; для cos 2πx минимум теста у одного слоя '
    'из 2 нейронов, выбранная сеть хуже на 5 %. Тестовая ошибка везде близка к уровню шума.',
    '3. Необходимое число нейронов определяется формой функции — числом участков монотонности. Сети с одним '
    'нейроном в первом слое строят только монотонные функции, а избыточно сложная сеть для простой '
    'функции переобучается.',
    '4. На новых выборках кросс-валидация выбирает разные, но всегда близкие к лучшей архитектуры; '
    'по тестовой ошибке второй скрытый слой для функции одной переменной не дал преимуществ.']:
    p(text)
heading('8 Исходный код и воспроизведение')
p('Полная работа находится в lab4_mlp.ipynb: постановка, теория, реализация, проверки, эксперименты '
  'и выводы; ноутбук сохранён с выполненными ячейками. Нужны только NumPy и Matplotlib, seed = 42. '
  'Сборщик build_notebook.py выполняет те же ячейки. Отчёт создаётся report/make_report.py из '
  'tables.json и тех же рисунков; для этого нужен python-docx. Числа получены на компьютере автора; на другом компьютере из-за отличий в округлении часть обучений может сойтись иначе, и выбор между почти равными архитектурами может поменяться.')
p('Источник: Пролубников А. В. Машинное обучение. Нейронные сети. НГУ, 2025. Разделы 4.6, 5.2–5.5, 5.7; '
  'задание 11, стр. 115–116.')

doc.core_properties.title = 'Лабораторная работа 4 Многослойный перцептрон для регрессии'
doc.core_properties.subject = 'Задание 11 на странице 115'
doc.core_properties.author = ''
doc.core_properties.last_modified_by = ''
output = HERE / 'Отчёт_лаба4_многослойный_перцептрон.docx'
doc.save(output)
print(f'OK: {output}')
