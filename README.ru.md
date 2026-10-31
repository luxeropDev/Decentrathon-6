# Soup Kernel Challenge: быстрее и экономнее обучение Qwen2.5 с LoRA на T4

[English](README.md) · **Русский**

Решение для кейса [Soup](https://github.com/MakazhanAlpamys/Soup) на Decentrathon 6.0. Команда
`soup train` (soup-cli 0.77.0) дообучает Qwen2.5-1.5B-Instruct в 4-битном формате NF4 с LoRA
на Kaggle Tesla T4. Наш пакет `solution/` ускоряет **тот же самый** запуск в 1,486 раза и
снижает пиковое потребление видеопамяти в 6,2 раза. Для этого используются собственные
Triton-ядра, декодер без вычислений на паддинге и выгрузка активаций в память CPU. Модель,
данные, батчи, настройки LoRA, оптимизатор и выходные данные Soup остаются прежними.

| Метрика (официальный harness, Kaggle T4) | Базовый Soup | Наше решение | Изменение |
|---|---:|---:|---:|
| Время `soup train`, медиана двух запусков | 81,33 с | **54,73 с** | **в 1,486 раза быстрее** |
| Пиковая память GPU (nvidia-smi) | 14 345 MiB | **2 311 MiB** | **в 6,207 раза меньше** |
| Eval loss на публичных отложенных строках | 2,04964 | 2,04963 | не изменился (−0,000 %) |
| Доля наших Triton-ядер во времени обучения | — | 13,9 % | правило: ≥ 5 % |
| `harness/check_rules.py` | — | **10 из 10 PASS** | |
| GPU-тесты `pytest solution` (T4) | — | 40 passed | |

Финальный код решения: коммит `ae8cb0cbeba6c84c6b255cdff966c97561bb309c`. Если не указано
иное, все цифры взяты из одного официального запуска этого коммита на Kaggle.

## Содержание

- [Быстрый запуск](#быстрый-запуск)
- [Как это работает](#как-это-работает)
- [Архитектура](#архитектура)
- [Собственные Triton-ядра](#собственные-triton-ядра)
- [Структура репозитория](#структура-репозитория)
- [Корректность](#корректность)
- [Результаты](#результаты)
- [Полное воспроизведение на GPU](#полное-воспроизведение-на-gpu)
- [Типичные проблемы](#типичные-проблемы)
- [Ограничения](#ограничения)
- [Материалы для сдачи](#материалы-для-сдачи)
- [Источники и лицензия](#источники-и-лицензия)

## Быстрый запуск

Запуск бывает двух уровней. Уровень 1 проверяет код без GPU. Уровень 2 — настоящий benchmark:
он требует GPU NVIDIA (замеры сделаны на Tesla T4) и скачивания модели и данных.

**Уровень 1: проверка кода на Linux без GPU (5–10 минут, основное время уходит на `pip`).**
Интерпретатор Triton выполняет наши ядра на CPU на маленьких размерностях.

```bash
git clone https://github.com/BAITC-Hacks/hack-88c7b2ca-without-testing-function.git soup-kernels
cd soup-kernels
python -m venv .venv && source .venv/bin/activate        # проверено на Python 3.12
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "soup-cli[train]==0.77.0" "transformers==5.16.1" "peft==0.20.0" "trl==0.29.1" \
    "accelerate==1.14.0" "triton==3.6.0" pytest
TRITON_INTERPRET=1 python -m pytest solution -q          # наши ядра и патченный шаг обучения
SOUP_APPLY_SOLUTION=1 python -m pytest tests -q         # 79 регрессионных тестов Soup с патчами
```

Признак успеха — `20 passed, 18 skipped` (пропущенным тестам нужны CUDA или bitsandbytes) и
`79 passed`. Это доказывает, что ядра и патчи вычисляют тот же шаг обучения, что и исходный код.
О скорости этот уровень ничего не говорит.

**Уровень 2: benchmark (Kaggle T4, около 30 минут).** Откройте
[kaggle_notebook.ipynb](kaggle_notebook.ipynb) в Kaggle (**File → Import Notebook**). Выберите
**Accelerator: GPU T4 x2** и **Internet: on**, затем нажмите **Run All**. Ноутбук клонирует
репозиторий на `COMMIT = ae8cb0c…`, ставит зафиксированные версии пакетов, запускает GPU-тесты
и официальный harness (base, ours, ours, base), а затем `check_rules.py`. Признак успеха —
`ALL CHECKS PASSED` и таблица ускорения и памяти, как выше. Если репозиторий приватный, сначала
добавьте Kaggle secret `GITHUB_TOKEN`: fine-grained token с правом Contents: Read-only на этот
репозиторий.

## Как это работает

Базовый Soup на T4 теряет большую часть шага в четырёх местах. Для каждого в `solution/` есть
своё решение:

| Где базовый Soup теряет время и память | Что делаем мы | Где в коде |
|---|---|---|
| **Обходы через fp32.** Остаточный поток, нормализации и связанный эмбеддинг остаются в fp32. bitsandbytes деквантует NF4 в fp32. Каждый fp16 GEMM обёрнут в fp32-копии, и autograd их хранит. | Поток данных в fp16 через весь декодер. Слитые ядра для нормализации, RoPE, деквантования NF4 и cross-entropy сохраняют все точки округления базового Soup. | `kernels/`, `patches/qwen2.py`, `patches/bnb.py` |
| **Паддинг.** TRL дополняет каждый батч до самой длинной строки: 43 % обрабатываемых токенов — паддинг (52 890 реальных из 91 856). | Декодер считает только реальные токены. Паддинг убирается внутри батча, строки разных батчей не смешиваются. Attention считается по строкам с причинной маской. Маски dropout генерируются на дополненной форме теми же вызовами RNG, поэтому каждый токен получает ту же маску, что и в базовом Soup. | `patches/packed.py` |
| **Логиты.** Логиты размером [токены × 151 936] несколько раз копируются в fp32 ради loss и метрик TRL. | lm_head и cross-entropy считаются чанками, без тензора логитов. Один проход ядра даёт loss, энтропию, точность и построчный loss для Soup. | `kernels/cross_entropy.py`, `patches/metrics.py` |
| **Активации для backward.** Около 68 КБ на токен на слой. | Активации нижних слоёв сверх бюджета 400 MiB копируются в pinned-память CPU на отдельном CUDA stream. В backward они возвращаются на слой раньше, чем понадобятся. PCIe на T4 даёт 13 ГБ/с. Attention хранит k/v без повторения по группам GQA. | `Offload`, `RowAttention` в `patches/packed.py` |

Небольшие улучшения:

- Замороженный связанный эмбеддинг хранится в fp16 только после побитовой проверки, что все
  его fp32-значения точно представимы в fp16. Иначе он остаётся в fp32
  ([storage.py](solution/patches/storage.py)).
- Triton-ядра компилируются в фоновом потоке, пока Soup импортирует модули. Входы
  детерминированные, RNG не затрагивается, время компиляции входит в замер
  ([warmup.py](solution/warmup.py)).
- `import trl` использует уже построенную transformers таблицу установленных пакетов вместо
  повторного сканирования. Это около 2 с экономии на старте
  ([metrics.py](solution/patches/metrics.py)).

Работа шла в три измеренные фазы. Фаза 1 (`07de768`, поток данных в fp16): x1,218 / x2,234.
Фаза 2 (`bba395e`, упаковка, слитый head, пересчёт слоёв): x1,457 / x5,230. Фаза 3 (`ae8cb0c`,
выгрузка активаций): x1,486 / x6,207. Каждый официальный результат получен в своей сессии Kaggle.

## Архитектура

```mermaid
flowchart TD
    H["harness/_train.py: soup train"] --> AP["solution.apply()"]
    AP --> WU["warmup.py: компиляция Triton в фоновом потоке"]
    AP --> PT["патчи: trl, transformers, bitsandbytes"]
    PT --> CL["SFTTrainer.compute_loss (metrics.py)"]
    CL --> PK["packed_loss (packed.py): только реальные токены"]
    PK --> EMB["связанный эмбеддинг в fp16 (storage.py)"]
    EMB --> DL["28 слоёв декодера"]
    DL --> HEAD["FusedHeadCrossEntropy: lm_head + CE чанками"]
    HEAD --> MET["loss, энтропия, точность, строки rewind для Soup"]

    subgraph LAYER["один слой декодера"]
        N1["ядра rmsnorm_fwd / bwd"] --> QKV["q, k, v: NF4Linear + LoRA на q, v"]
        QKV --> RP["qk_rope_kernel"]
        RP --> RA["RowAttention: memory-efficient attention, k/v без повторения"]
        RA --> O["o_proj: NF4Linear"]
        O --> N2["ядра rmsnorm"]
        N2 --> MLP["gate, up, down: NF4Linear + SwiGLU из стартового набора"]
    end

    DL --- LAYER
    QKV -.-> NF4["nf4_dequant_kernel: NF4 в fp16"]
    MLP -.-> NF4
    DL <-.-> OFF["Offload: pinned-память CPU, отдельный CUDA stream, prefetch на 1 слой"]
    HEAD -.-> CE["ядра ce_fwd / ce_bwd"]
    H --> EV["eval_adapter.py + check_rules.py: качество и 10 проверок"]
```

## Собственные Triton-ядра

GPU-время каждого ядра в официальном запуске `ae8cb0c`: первый запуск решения, шаги 3–64,
измерено harness через CUDA events.

| Ядро | Файл | Что заменяет | GPU-время |
|---|---|---|---:|
| `nf4_dequant_kernel` | [kernels/nf4.py](solution/kernels/nf4.py) | декодирование absmax в bitsandbytes + NF4 → fp32 + приведение к fp16, за один проход | 2 499 мс |
| `rmsnorm_fwd_kernel` | [kernels/rmsnorm.py](solution/kernels/rmsnorm.py) | сложение с остатком + Qwen2RMSNorm + fp16-копии для каждого потребителя | 403 мс |
| `rmsnorm_bwd_kernel` | там же | около 10 операций autograd; градиенты потребителей суммируются в fp32 | 381 мс |
| `ce_fwd_kernel` | [kernels/cross_entropy.py](solution/kernels/cross_entropy.py) | приведение к fp32 + CE, энтропия и точность TRL, построчный CE Soup, за один онлайн-проход | 358 мс |
| `qk_rope_kernel` | [kernels/rope.py](solution/kernels/rope.py) | сложение с LoRA + RoPE в fp32 + приведение q и k к fp16 (forward и backward) | 233 мс |
| `ce_bwd_kernel` | там же, где CE | softmax − one-hot из fp16-логитов и сохранённого lse, на месте | 136 мс |
| `cast_fp16_kernel` | [kernels/cast.py](solution/kernels/cast.py) | копии fp32 → fp16 (итоговые скрытые состояния; эмбеддинг, один раз) | 6 мс |
| **все наши (проверка 4)** | | | **14,1 % / 13,9 %** в двух запусках |

Пример SwiGLU из стартового набора по-прежнему считает активацию MLP. Нашим ядром он не
считается.

## Структура репозитория

```text
solution/                 всё, что копирует жюри
├── __init__.py           apply(): ставит патчи и запускает поток прогрева
├── kernels/              наши @triton.jit ядра (nf4, rmsnorm, rope, cross_entropy, cast)
├── patches/
│   ├── packed.py         декодер на реальных токенах, RowAttention, Offload, запасной пересчёт
│   ├── qwen2.py          патчи forward Qwen2, слоя декодера и RMSNorm
│   ├── bnb.py            bitsandbytes.matmul_4bit -> NF4Linear (наше деквантование + cuBLAS)
│   ├── metrics.py        trl SFTTrainer.compute_loss на пути Soup без логитов
│   └── storage.py        побитово точное fp16-хранение замороженного эмбеддинга
├── warmup.py             фоновая компиляция Triton
├── swiglu.py             пример из стартового набора (не считается нашим)
└── test_*.py             тесты ядер, интеграции и фазы 3
harness/  tests/  task/  templates/   файлы организаторов, не изменены
tools/                    скрипты профилирования и замеров, использованные в docs
docs/                     журналы замеров: BASELINE_PROFILE, OPTIMIZATION_PHASE_2, _3, RESULTS
kaggle_notebook.ipynb     ноутбук для воспроизведения (COMMIT = ae8cb0c…)
```

## Корректность

- **GPU, Kaggle T4, коммит `ae8cb0c`: `pytest solution` — 40 passed.**
  - Каждое ядро сравнивается с PyTorch или bitsandbytes. NF4 и RoPE совпадают побитово, RMSNorm
    и CE — в пределах ulp fp16.
  - Forward у RowAttention совпадает побитово. Его градиенты не выходят за разброс между
    повторными запусками самого SDPA.
  - Маски dropout совпадают побитово, и состояние RNG после генерации то же самое.
  - Выгрузка активаций даёт градиенты, побитово равные хранению активаций на GPU.
  - Полный шаг обучения через патченный trainer проверяется в 6 вариантах против исходного шага
    transformers / peft / bitsandbytes. Сравниваются loss, градиенты LoRA, энтропия, точность,
    число токенов и строки rewind.
- **Регрессионные тесты Soup с нашими патчами:** 79 passed (проверка 10 официального запуска).
- **Качество:** eval loss 2,04963 против 2,04964 у базового Soup, то есть практически не
  изменился. Кривая loss отличается от базовой не более чем на 0,03 % на первом шаге и на 0,01 %
  в среднем (проверка 6).

## Результаты

Официальный протокол в одной сессии Kaggle (Tesla T4): `harness/run_task.py --repeats 2` (base,
ours, ours, base), затем `harness/check_rules.py` и `harness/score.py`, коммит `ae8cb0c`:

| | Базовый Soup | Наше решение | Отношение |
|---|---:|---:|---:|
| Время `soup train`, запуск 1 / запуск 2 | 78,9 / 83,73 с | 54,1 / 55,36 с | |
| медиана | 81,33 с | **54,73 с** | **x1,486** |
| 64 шага обучения | 58,32 с | 32,41 с | x1,80 |
| Пиковая память GPU (nvidia-smi, максимум из 2) | 14 345 MiB | **2 311 MiB** | **x6,207** |
| Eval loss | 2,04964 | 2,04963 | −0,000 % |
| Проверки | | ALL 10 PASSED | |

- Время первых запусков восстановлено из напечатанных медиан: в хвосте лога видны только
  вторые запуски.
- Время самого базового Soup меняется от сессии к сессии Kaggle (76,7–88,5 с в наших сессиях
  фазы 3). Поэтому сравнивать можно только отношения внутри одной сессии.
- Сравнения с предыдущим лучшим кандидатом (C2, `bba395e`) внутри одной сессии приведены в
  [docs/OPTIMIZATION_PHASE_3.md](docs/OPTIMIZATION_PHASE_3.md): −1,7 с и −432 MiB в двух раундах.

## Полное воспроизведение на GPU

Нужен Linux с GPU NVIDIA. Замеры сделаны на Tesla T4 16 ГБ, CUDA 12.8, torch 2.11. При первом
запуске с Hugging Face скачиваются Qwen2.5-1.5B-Instruct (около 3 ГБ) и датасет.

```bash
pip install "soup-cli[train]==0.77.0" "transformers==5.16.1" "peft==0.20.0" "trl==0.29.1" \
    "bitsandbytes==0.50.2" "accelerate==1.14.0" pytest
python task/prepare_data.py              # создаёт data/train.jsonl и data/eval_public.jsonl
python -m pytest solution -q             # GPU-тесты: ожидается 40 passed
SOUP_APPLY_SOLUTION=1 python -m pytest tests -q
python harness/run_task.py --repeats 2   # base, ours, ours, base -> runs/result.json (~25 минут)
python harness/check_rules.py            # ожидается ALL CHECKS PASSED
python harness/score.py runs/result.json
python tools/summarize.py                # GPU-время и число запусков каждого ядра
```

## Типичные проблемы

| Симптом | Причина и решение |
|---|---|
| Много тестов `skipped` | Им нужны CUDA и bitsandbytes. Для уровня 1 это нормально. |
| `git clone` на Kaggle падает с 401 / 404 | Репозиторий приватный: добавьте secret `GITHUB_TOKEN` (Contents: Read-only). |
| Проверка 9 падает («GPUs idle at start») | GPU занят другим процессом. Перезапустите сессию и не запускайте ничего параллельно. |
| Ошибки скачивания с Hugging Face или лимиты | Задайте `HF_TOKEN` (Kaggle secret или локальная переменная окружения). |
| Уровень 1 работает медленно | Интерпретатор Triton исполняет ядра на CPU. Размерности в тестах маленькие, ожидайте 1–3 минуты. |
| Абсолютное время отличается от нашего | Машины Kaggle различаются. Сравнивайте base и ours из одной сессии. |

## Ограничения

- **Только публичные строки.** Замеры сделаны на публичных строках. Скрытые строки и seed жюри
  меняют длины батчей. Число выгружаемых слоёв зависит от числа реальных токенов в каждом батче.
- **Цена выгрузки.** Выгрузке нужны pinned-память CPU (до ~2 ГБ на самом длинном батче) и
  пропускная способность PCIe. На T4 копирование скрывается за вычислениями.
- **Нижняя граница памяти.** Если на GPU остаётся меньше ~400 MiB активаций, пик перестаёт
  снижаться: 2 057 MiB аллоцированной памяти занимают веса, fp16-эмбеддинг и head.
- **Область быстрого пути.** Он рассчитан на условия этой задачи: Qwen2, fp16 autocast, NF4 или
  обычные замороженные линейные слои, один стандартный LoRA-адаптер на attention, паддинг справа.
  В остальных случаях работает исходный код.
- **Приватные операторы PyTorch.** RowAttention напрямую вызывает memory-efficient attention
  PyTorch (torch 2.11). Как и у SDPA, его backward на длинных строках не детерминирован
  побитово.
- **Хуки.** Saved-tensor hooks отключают проверку версий autograd для выгружаемых слоёв. На
  этом пути сохранённые тензоры не изменяются на месте (проверено ревью). `OFFLOAD == "test"`
  используется только CPU-тестом выгрузки; на CUDA путь тот же.
- **Компиляция входит в замер.** Время компиляции Triton учитывается во времени запуска.

## Материалы для сдачи

- Репозиторий, который проверяет платформа:
  [BAITC-Hacks/hack-88c7b2ca-without-testing-function](https://github.com/BAITC-Hacks/hack-88c7b2ca-without-testing-function)
  (ветка `main`). Полная история разработки — в его ветке `submission`.
- Финальный коммит решения: `ae8cb0cbeba6c84c6b255cdff966c97561bb309c` (есть в обеих ветках).
- Публичный Kaggle-ноутбук, видео и презентация: см. [SUBMISSION.md](SUBMISSION.md).
- Журналы замеров: [docs/OPTIMIZATION_PHASE_3.md](docs/OPTIMIZATION_PHASE_3.md),
  [docs/OPTIMIZATION_PHASE_2.md](docs/OPTIMIZATION_PHASE_2.md), [docs/RESULTS.md](docs/RESULTS.md) (фаза 1).

## Источники и лицензия

- Онлайн-softmax: M. Milakov, N. Gimelshein, *Online normalizer calculation for softmax*, 2018.
- lm_head + CE чанками без логитов: E. Wijmans et al., *Cut Your Losses in Large-Vocabulary
  Language Models*, 2024. Мы взяли только идею; наш код использует GEMM cuBLAS и наши CE-ядра.
- Слитый CE (Liger Kernel, Unsloth) и выгрузка активаций (PyTorch `save_on_cpu`) — идеи того
  же рода. Их код не использован и не скопирован.
- RMSNorm (Zhang & Sennrich, 2019), RoPE (Su et al., RoFormer, 2021), NF4 и двойная
  квантизация (Dettmers et al., QLoRA, 2023), руководства Triton.

Лицензия Apache-2.0, см. `LICENSE` и `NOTICE`. Пять файлов в `tests/` взяты из Soup v0.77.0
(Apache-2.0). Данные: [AmanMussa/kazakh-instruction-v2](https://huggingface.co/datasets/AmanMussa/kazakh-instruction-v2),
казахский перевод [Stanford Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca)
(CC BY-NC 4.0). Модель: [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache-2.0).
