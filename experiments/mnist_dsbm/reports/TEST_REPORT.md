# Проверки поставки MNIST DSBM

Дата подготовки: 22 декабря 2026 года. **Полноценные исследовательские эксперименты не запускались.**

## Итог

- Unit/integration suite: **117/117 PASS**, failures=0, errors=0, skipped=0.
- Время suite внутри процесса после импортов: **2.76 с**.
- Отдельный bounded smoke на настоящем offline MNIST: **19/19 PASS**, **2.45 с** внутри функции smoke.
- Сборка wheel, его локальная установка без dependencies, запуск установленного CLI и offline lock check: **PASSED**, **7.88 с**.
- Hash всех файлов `src/bridge_mnist/*.py` после полного suite совпадает с `unit_tests.json`.
- В каталоге поставки нет `runs/` и нет `.pt` checkpoints. Временные тестовые веса удалены.

Времена выше относятся к программным проверкам на микроскопических входах. Они **не предсказывают** время предобучения исследовательской базы.

## Проверенные блоки

| Модуль тестов | Тестов | Итог |
|---|---:|---|
| `test_analysis.py` | 17 | PASS |
| `test_cli.py` | 10 | PASS |
| `test_configs.py` | 9 | PASS |
| `test_data_rewards.py` | 20 | PASS |
| `test_dsbm.py` | 8 | PASS |
| `test_protocol.py` | 27 | PASS |
| `test_rl.py` | 14 | PASS |
| `test_workflow.py` | 12 | PASS |

Тесты проверяют реальные инварианты, а не только импорт модулей:

1. Standard EM variance `sigma**2*dt` на каждом шаге, включая последний; отсутствие state clipping.
2. Gaussian likelihood ratio против прямой разности log densities; KL с суммой по всем пикселям.
3. Brownian conditional variance, target drift и elapsed time в обоих направлениях.
4. Несколько alternating DSBM-проекций с обновлением обеих сетей, настоящим anchor endpoint и неизменностью противоположной сети внутри проекции.
5. Восстановление optimizer/RNG/cache и совпадающее CPU-продолжение на границе проекции или батча.
6. Все семь адаптеров, supervised oracle, frozen base/evaluators и detached terminal hard reward.
7. Нулевой задачный сигнал при нулевом reward и нулевом контроллере; возможность KL-only updates при ненулевом контроллере.
8. Активное PPO clipping при нескольких epochs без дополнительных запросов hard reward.
9. EA сохраняет все source-группы; полный EA→GRPO switch отключает sampling proposal и бонус.
10. RAM-local scaling, AM adjoint и явная smooth-reward привилегия.
11. SHA256 настоящих offline NPZ, FIT/VAL без пересечения, запрет TEST в fitting/calibration, balanced mixture.
12. Согласованный slant/mean-ink criterion, неподвижный threshold, strict binary reward и явные ошибки для NaN/Inf.
13. Точное empirical W1 при разных размерах выборок; AUC, включая неопределённую query AUC у oracle.
14. Quality gate для обоих направлений, evaluator accuracy, source/base/task/data bindings; test_only и stale manifests отвергаются.
15. CLI help/plan/config validation и dispatch; один production U-Net forward на 32×32; реальные parameter counts.
16. Workflow FIT/VAL/TEST separation, query budgets, failure history, запрет перезаписи чужого config, resume и сохранение фактического training seed в финальной оценке.
17. Агрегатор сохраняет failed/missing/nonfinite/outliers, не создаёт независимых seeds из дубликатов, не объединяет несовместимые задачи/базы/бюджеты и различает VAL/TEST.

В orchestration-тестах качественный контекст явно замокан только внутри unittest. Сам production quality gate проверяется отдельно и не ослаблен. Скалярные данные для проверки агрегатора помечены test_only; это не научные результаты.

## Что именно делал real-MNIST smoke

Использованы ограниченные FIT/VAL-пулы offline MNIST и искусственный тестовый критерий по mean ink с разрешением всех десяти классов: качество почти необученного классификатора не должно определять прохождение software test. Это не одна из исследовательских задач.

| Компонент | Жёсткий лимит |
|---|---:|
| Размер изображения | 16×16 |
| U-Net width | 4 |
| DSBM projections | 4 |
| Updates на projection | 2 |
| Всего DSBM optimizer updates | 8 |
| SDE steps | 4 |
| Updates каждого тестового CNN-оценщика | 2 |
| Fresh batches каждого RL-метода | 1 |
| Hard terminal calls каждого RL/AM-метода | 16 |
| Epochs / optimizer updates метода | 2 |
| Oracle target exposures | 8 |

У hard-reward методов в конкретном микробатче группы оказались вырожденными, поэтому их controller weights не изменились; этот факт сохранён как `weights_changed=false`. Это не объявляется улучшением. Ненулевые policy updates, реальные clipped updates и отсутствие ложного градиента на all-fail группах независимо проверяются в unit tests. AM и supervised matching выполняют соответствующие privileged обновления. Во всех случаях base/evaluator weights остаются неизменными.

Smoke не открывал TEST. Временные веса удаляются и не могут быть использованы как исследовательская база. В suite чтение TEST-файла проверяется только для разрешённого evaluation API; TEST не участвует в обновлениях параметров.

## Среда и установка

- Python: `3.12.16`.
- PyTorch: `2.16.0+cpu`.
- NumPy: `2.3.5`.
- Pillow: `13.0.0`.
- Linux CPU, 2 PyTorch threads; CUDA не использовалась.
- `.python-version` выбирает 3.12.
- Genuine `uv.lock`, offline consistency check успешен; для Python 3.12 Linux/Windows core versions совпадают с проверенной средой.
- Свежая установка всех dependencies через `uv sync` здесь не проводилась: wheel проверен в отдельной временной venv с уже имеющимися dependencies, без скачивания большого PyTorch wheel.
- Python 3.10/3.11 и GPU остаются непроверенными runtime-вариантами, несмотря на совместимые dependency markers.

## Воспроизведение проверок

```bash
uv sync --frozen
uv run --frozen python scripts/check.py
uv run --frozen bridge-mnist --threads 2 smoke --output reports/smoke
uv run --frozen bridge-mnist plan --config configs/suite.json
```

Дополнительная developer-проверка wheel в уже подготовленной среде:

```bash
python scripts/check_package.py
```

## Файлы доказательств и ограничения

- [unit_tests.json](unit_tests.json): имена всех тестов, статусы, runtime, SHA256 исходных модулей.
- [smoke.json](smoke/smoke.json): измеренные счётчики и все 19 smoke-инвариантов.
- [packaging.json](packaging.json): фактические команды сборки/установки/CLI и return codes.
- [previous_pilot.json](previous_pilot.json): отдельно помеченные исторические агрегаты предыдущего SBFlow-пилота.

Проверки не устанавливают convergence DSBM, image quality, эффективность EA, предпочтительный baseline, оптимальные гиперпараметры, независимость нескольких pretrained bases или runtime большого pretrain. Эти вопросы оставлены будущим экспериментам, как и было запрошено.
