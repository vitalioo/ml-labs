# Машинное обучение — лабораторные работы

Курс «Машинное обучение. Нейронные сети» (А. В. Пролубников, НГУ, 2025).

## Структура

```
ml-labs/
├── lab1_knn/          # Лаба 1. Классификация растровых изображений с помощью kNN (задания 4, 5, стр. 69)
│   ├── lab1_knn.ipynb # вся лаба в виде ноутбука (с выводами)
│   └── report/        # отчёт .docx и картинки
├── requirements.txt
└── README.md
```

Следующие лабы добавляются рядом: `lab2_.../`, `lab3_.../` и т. д.

## Запуск

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Ноутбуки открываются прямо в PyCharm (нужен плагин Jupyter, в PyCharm Professional он есть) или через `jupyter notebook`.
