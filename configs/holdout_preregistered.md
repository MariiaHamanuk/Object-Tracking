# Пре-реєстрація перевірки на holdout

Записано 2026-12-08, до запуску будь-якого варіанта з V-JEPA на 240 holdout-відео
(`configs/splits/test_holdout.txt`). Holdout запускається один раз, рівно з цими конфігураціями, і результати
наводяться, якими б вони не були.

## Середовище

Усі запуски, зокрема базовий, в одному середовищі Colab (та сама GPU, ті самі бібліотеки). Лише різне залізо
рухає OSTrack на ~0.6 AUC і ~2 ORR_all (`results/compare_dev/comparison.md`: `ostrack_official_dev` проти
`ostrack_ours_dev`).

## Запуски

Спільне: `--reloc-verify 3 --verify-min 0.6`, кеш V-JEPA 2 ViT-L кожні 8 кадрів, causal clip з 16 кадрів з
кроком 2.

| id | назва | прапорці | питання |
|---|---|---|---|
| H0 | `holdout_ostrack` | (немає) | базовий запуск у тому самому середовищі |
| H1 | `holdout_vjepa_best` | `--memory-guard 0.2 --drift-check --motion 0.2` | чи узагальнюється найкращий варіант без предиктора (головне твердження) |
| H2 | `holdout_vjepa_best_judge` | H1 + `--judge vjepa --judge-delta delta` | чи допомагає суддя з V-JEPA |
| H3 | `holdout_dinov2_best` | прапорці H1 на кеші DINOv2 | V-JEPA проти ознак зображень |
| H4 | `holdout_ostrack_sfX` | `--search-factor X` | чи дає те саме просто ширше вікно |
| H5 (якщо стане часу) | `holdout_vjepa_pred` | `--occlusion-warning both --drift-check --motion 0.2 --online-predictor --future-candidates 2` | варіант із предиктором |

Правила, зафіксовані наперед:

- delta: значення, яке обирає `scripts/analyze_judge.py` на 40 train-відео (`configs/splits/warning_train.txt`)
  у кроці 4 `notebooks/colab_dev_experiments.ipynb`; на dev не підбирається.
- X: search factor (5 або 6) з вищим ORR_all на dev у кроці 1; H4 запускається, лише якщо він кращий за 4 за
  ORR_all на dev.

## Аналіз (зафіксований наперед)

- Головні показники: ORR_all і AUC для H1 проти H0.
- `scripts/compare.py --base holdout_ostrack ...`: парний бутстреп по відео (10000 вибірок, seed 0) з 95% CI і
  тест знаків по відео, де AUC змінився більше ніж на 0.05.
- Виграш стверджується, лише якщо його 95% CI не містить 0. Решта порівнянь (H2 проти H1, H3 проти H1, H4 проти
  H0) подаються як дослідницькі.
- Для кожного запуску наводяться ORR (locked before) і ORR за довжиною оклюзії.

## Зміни після dev, до запуску holdout (2026-12-10)

Записано після `notebooks/colab_dev_experiments.ipynb`, до запуску будь-якого варіанта на holdout.

- H2 не запускається. На train обрано delta = 0.3 (`results/judge_train/judge.json`), і з ним суддя на dev не змінив
  жодного рішення: `colab_vjepa_best_judge_dev` збігається з `colab_vjepa_best_dev` на всіх 40 відео
  (`results/compare_judge_vs_best/comparison.md`). Отже, H2 повторив би H1. Суддю подаємо як негативний результат
  на dev.
- H4 не запускається за правилом вище: search factor 5 і 6 гірші за 4 на dev (ORR_all -17.0 і -27.4,
  `results/compare_step1/comparison.md`).
- Решта без змін: H0, H1, H3 і, якщо стане часу, H5. Головне твердження і аналіз ті самі; H3 проти H1 лишається
  дослідницьким.
