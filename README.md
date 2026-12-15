# Object-Tracking

Трекінг одного об'єкта на відео з оклюзіями: OSTrack, доповнений замороженою відеомоделлю V-JEPA 2
(енкодер і предиктор). Дані: LaSOT.

## Структура

```
baselines/OSTrack/   OSTrack (git submodule)
configs/             yaml і списки відео (configs/splits)
scripts/             запуск трекінгу, кешування V-JEPA, навчання, оцінка
src/data/            LaSOT: читання анотацій, потокове завантаження з HuggingFace, підвибірки
src/eda/             статистика й графіки для EDA
src/vjepa/           енкодер і предиктор V-JEPA 2
src/tracker/         обгортка над OSTrack, релокалізація, fusion, детектор
src/eval/            AUC / P / NP, ORR
notebooks/           ноутбуки для Kaggle
results/             метрики (csv/json)
demo/                GIF truck-16: OSTrack губить ціль, з V-JEPA знаходить (demo/README.md)
tests/               тести метрик (IoU, AUC/P, епізоди оклюзії, ORR / ORR_all)
docs/                proposal, опис інтеграції
```

## Запуск

```bash
git clone --recurse-submodules <repo-url>
conda env create -f environment/ostrack.yml
conda env create -f environment/vjepa.yml
```

Експерименти запускаються на Kaggle (GPU T4 x2, Internet on): ноутбук клонує репозиторій, кадри LaSOT
читаються з HuggingFace потоково, тому датасет підключати не треба. Основні ноутбуки:
`notebooks/kaggle_final.ipynb` (фінальна система та абляції на dev) і
`notebooks/kaggle_best_holdout.ipynb` (перевірка на 240 test-відео поза dev).

Окремі кроки локально:

```bash
python scripts/fetch_lasot_annotations.py                 # анотації для EDA і оцінки
python scripts/cache_vjepa.py --sequences configs/splits/dev_occlusion.txt --surprise
python scripts/run_ostrack_lasot.py --checkpoint OSTrack_ep0300.pth.tar \
    --sequences configs/splits/dev_occlusion.txt --vjepa-cache cache/vjepa --reloc-verify 3 --verify-min 0.6
python scripts/evaluate.py --results results_raw/<run>/lasot --name <run> --sequences configs/splits/dev_occlusion.txt
python -m pytest tests -q                                  # тести метрик, без GPU і даних
```

## Набори відео

- `configs/splits/dev_occlusion.txt`: 40 test-відео з найбільшою кількістю оклюзій, по одному на клас; на
  них порівнюються всі варіанти.
- `configs/splits/test_holdout.txt`: решта 240 test-відео, лише для фінальної перевірки.
- `configs/splits/train_fusion.txt`: 280 train-відео (4 на клас) для навчання fusion.
- `configs/splits/warning_train.txt`: 40 train-відео для навченої тривоги про оклюзію.

## Метрики

AUC, Precision (20 px) і Normalized Precision (0.2) за протоколом pytracking. ORR_all: частка всіх епізодів
оклюзії, після яких трекер протягом 30 кадрів знову на цілі (IoU > 0.5). ORR: те саме лише для епізодів,
де трекер був на цілі перед оклюзією.

## Результати

Holdout: 240 test-відео LaSOT поза dev, 570 863 кадри, 483 оклюзії у 122 відео. Конфігурацію зафіксовано
на dev до запуску. В дужках різниця з OSTrack і 95% довірчий інтервал (парний bootstrap по відео,
10 000 вибірок, seed 0).

| варіант | AUC | ORR | ORR_all | відео +/−/= | sign p |
|---|---|---|---|---|---|
| OSTrack (baseline) | 71.55 | 77.8 | 62.3 | | |
| + V-JEPA 2 | 71.89 (+0.34 [−0.33, +1.08]) | 79.8 (+2.0 [−0.5, +4.7]) | 65.2 (+2.9 [−0.5, +6.2]) | 23/18/199 | 0.53 |
| + DINOv2 (контроль) | 71.94 (+0.39 [−0.53, +1.28]) | 79.0 (+1.1 [−1.8, +3.9]) | 64.2 (+1.9 [−1.8, +6.0]) | 29/28/183 | 1.00 |

Висновок: на holdout покращення ORR_all на ~3 п.п., але жоден інтервал не виключає 0, тобто значущого
ефекту немає. DINOv2 дає те саме приблизно в 12 разів дешевше, тож виграш дає сама перевірка кандидатів
після втрати, а не модель світу V-JEPA. Предиктор V-JEPA як «суддя» перемикань не кращий за власне правило
OSTrack. На dev той самий модуль поверх LoRAT-L і SuperDiMP дає ORR_all +3.3 і +6.9 (CI теж включають 0),
fps падає приблизно вдвічі. Повна таблиця: `results/compare_holdout/comparison.md`, dev-абляції:
`results/compare_dev/comparison.md`.

Відтворити таблицю holdout з закомічених per-sequence результатів (без GPU; bootstrap 10 000 вибірок на CPU займає до ~20 хв):

```bash
python scripts/compare.py --base holdout_ostrack holdout_vjepa_best holdout_dinov2_best \
    --seed 0 --md results/compare_holdout/comparison.md
```

## AI usage

- **Інструменти:** Claude (Claude Code) і ChatGPT.
- **Для чого:** рефакторинг і спрощення коду; адаптери під інші трекери (LoRAT, SuperDiMP, ODTrack);
  скрипти оцінки (bootstrap, sign test) і графіків; ноутбуки Kaggle/Colab; налагодження помилок
  середовища; пошук і стислий виклад статей; чернетки тексту для постера, презентації та README.
- **Як перевіряли:** усі цифри в звіті беруться з `results/` і перераховуються скриптами, а не
  переписуються вручну. Baseline OSTrack звірили з опублікованими метриками LaSOT. Метрики перевірили
  на окремих відео, переглядаючи кадри (наприклад, truck-16). Кожну зміну коду запускали на dev перед
  holdout. Конфігурацію для holdout зафіксували заздалегідь, щоб не підганяти її. Код від AI читали
  й правили вручну; за висновки відповідає команда.

## Contribution statement

- **Марія Гаманюк:** дизайн інтеграції V-JEPA 2: fusion ознак (v1, v1h, v2a), релокалізація з перевіркою
  OSTrack; абляції, суддя на основі world model, holdout, контрольні експерименти.
- **Андрій Говоров:** EDA LaSOT і пайплайн даних; підвибірки dev / holdout / train; метрики оцінки, розбивка за
  довжиною і типом оклюзії; аналіз помилок; спільний дизайн тривоги про оклюзію.
- **Нестор Лейко:** відтворення базового OSTrack; кешування ознак V-JEPA 2, усі запуски на Kaggle / Colab
  (зокрема інші трекери); пайплайн запуску і документація; кандидати YOLO-World.

Усі учасники переглянули цей розподіл і погоджуються з ним.
