# Онбординг команды — Soup Kernel Challenge

Сначала прочитайте [CURRENT_STATUS.md](CURRENT_STATUS.md) (что сейчас лучшее и что открыто),
затем этот файл, затем [CONTRIBUTING.md](CONTRIBUTING.md) (как работать в Git) и
[TEAM_TASKS.md](TEAM_TASKS.md) (что взять). Подробный журнал всех замеров:
[docs/OPTIMIZATION_PHASE_2.md](docs/OPTIMIZATION_PHASE_2.md); фаза 1 — [README.md](README.md),
[docs/RESULTS.md](docs/RESULTS.md).

## 1. Что за задача

`soup train` (soup-cli 0.77.0) дообучает Qwen2.5-1.5B-Instruct на Kaggle Tesla T4: веса NF4 4-bit,
LoRA r=16 / alpha=32 / dropout 0.05 на `q_proj` и `v_proj`, batch 4, до 512 токенов, 64 шага, fp16
autocast. Нужно, чтобы **тот же самый** прогон шёл быстрее и занимал меньше VRAM, причём заметную
часть работы (≥ 5 % времени обучения) должны делать наши собственные `@triton.jit`-ядра из
`solution/`. Жюри копирует только папку `solution/` в чистую копию стартового набора и запускает
`harness/run_task.py` (base, solution, solution, base) и `harness/check_rules.py` на скрытых строках с
другим seed.

Баллы (100): корректность 20 (все проверки + ревью кода жюри), скорость `35·ln(s)/ln(s_best)`,
память `30·ln(m)/ln(m_best)`, README и воспроизводимость 15. Выигрыш меньше 5 % считается ничьей.
При равенстве баллов выше команда с лучшей памятью.

## 2. Откуда берётся выигрыш (архитектура)

В base Soup на T4 большая часть шага идёт не в fp16:

- `prepare_model_for_kbit_training` держит нормы и tied embedding в fp32;
- bitsandbytes `Linear4bit` возвращает результат в dtype входа;
- в итоге q/k/v, gate/up/down и вся поэлементная работа идут в fp32 с кастами вокруг каждого GEMM;
- вокруг lm_head на 151,936 токенов loss, accelerate и TRL делают несколько fp32-копий логитов.

Мы не трогаем GEMM: те же NF4-веса и те же fp16 cuBLAS-умножения. Убираем fp32-обходы вокруг них,
сливаем остальное в свои ядра и сохраняем точки округления base Soup.

```
apply()  (solution/__init__.py)  — вызывается harness до сборки модели
 ├─ warmup.start()               фоновая компиляция наших ядер (E16b)
 └─ patches.install()
     ├─ qwen2.py   Qwen2DecoderLayer / Qwen2RMSNorm / Qwen2ForCausalLM.forward
     │    └─ packed.py   декодер только на реальных токенах (E11) + пересчёт слоёв под бюджет (E14)
     │         ├─ fused_add_rmsnorm  → rmsnorm_fwd/bwd_kernel
     │         ├─ qk_rope            → qk_rope_kernel (LoRA add + RoPE + fp16)
     │         ├─ swiglu             → ядро-пример организаторов (не считается нашим)
     │         └─ FusedHeadCrossEntropy → lm_head чанками + ce_fwd/bwd_kernel, без логитов (E13)
     │    └─ storage.py  tied embedding в fp16, если это точно (E12, E17)
     ├─ bnb.py     bitsandbytes.matmul_4bit → nf4_dequant_kernel + F.linear
     └─ metrics.py trl.SFTTrainer.compute_loss → путь Soup без логитов (entropy, accuracy, rewind)
```

Каждый патч проверяет свои условия (CUDA, fp16 autocast, обучение, один обычный LoRA-адаптер, нет
хуков и KV-кэша, ожидаемые типы модулей). Если условие не выполнено, вызывается оригинальная функция.
Так проходят 79 регрессионных тестов Soup с фейковыми модулями (check 10).

Ключевые инварианты, на которых держится check 5/6 (одинаковые выходы и кривая loss):

- маски LoRA dropout рисуются **теми же вызовами RNG в том же порядке**, что и в peft, на padded-форме
  `[B, L, H]` (`_dropout_keep` в packed.py). Любой лишний вызов CUDA RNG (например `torch.randn` на
  GPU в warmup) ломает эквивалентность — именно так упал E16;
- градиент CE формируется в forward с ожидаемым масштабом GradScaler и перемасштабируется в backward
  (`metrics.expected_grad`, `FusedHeadCrossEntropy`);
- entropy, mean_token_accuracy, num_tokens и per-row loss для `rewind.jsonl` считаются из выходов
  нашего CE-ядра по формулам TRL/Soup;
- fp16-хранение эмбеддинга включается только после проверки бит-в-бит.

## 3. Наши Triton-ядра

| Ядро | Файл | Что делает |
|---|---|---|
| `rmsnorm_fwd_kernel` | solution/kernels/rmsnorm.py | residual add + Qwen2RMSNorm; пишет новый residual, fp32-выход (для LoRA) и до 3 fp16-копий для потребителей |
| `rmsnorm_bwd_kernel` | solution/kernels/rmsnorm.py | backward нормы, суммирует градиенты всех потребителей в fp32, как autograd |
| `qk_rope_kernel` | solution/kernels/rope.py | LoRA add + RoPE + cast в fp16 для q и k; с `inverse=1` — backward; бит-в-бит как эталон |
| `ce_fwd_kernel` | solution/kernels/cross_entropy.py | за один проход по fp16-строке: loss, log-sum-exp, entropy, argmax |
| `ce_bwd_kernel` | solution/kernels/cross_entropy.py | `softmax − onehot` по сохранённому lse, на месте, в fp16 |
| `nf4_dequant_kernel` | solution/kernels/nf4.py | double-quant absmax + NF4 → fp16 за один проход; бит-в-бит как bitsandbytes |
| `cast_fp16_kernel` | solution/kernels/cast.py | fp32 → fp16 с округлением как `Tensor.half()`: эмбеддинг один раз при setup, скрытые состояния перед lm_head каждый шаг |

`solution/swiglu.py` — пример организаторов; его ядра **не считаются** нашими ни под каким именем
(check 3 распознаёт переименованные копии). Доля наших ядер в C2 — 12.5 %; больше всего времени
у `nf4_dequant_kernel` (~2.4 s за прогон), затем `rmsnorm_fwd_kernel` (~0.46 s) и `qk_rope_kernel`
(~0.21 s).

Ручки настройки (меняются только в экспериментальных ветках):

| Константа | Файл | Сейчас | Смысл |
|---|---|---|---|
| `ACT_BUDGET_MIB` | solution/patches/packed.py | 1100 | сколько MiB активаций слои держат до backward; меньше → меньше пик, больше пересчёта |
| `HEAD_ROWS` | solution/kernels/cross_entropy.py | 256 | токенов в чанке lm_head+CE; меньше → меньше пик, чуть медленнее |
| `PACKED`, `COMPACT_EMBEDDING`, `FUSED_HEAD` | solution/patches/qwen2.py | True | включение E11 / E12 / E13 |
| `HEAD_CHUNKS` | solution/patches/qwen2.py | 8 | срезы словаря для padded-пути lm_head |
| `CHECK_ROWS` | solution/patches/storage.py | 8192 | блок проверки бит-в-бит эмбеддинга |

## 4. Самые важные файлы

| Файл | Зачем читать |
|---|---|
| `solution/__init__.py` | точка входа `apply()` |
| `solution/patches/packed.py` | основной путь обучения (упаковка, attention по строкам, dropout, пересчёт) |
| `solution/patches/qwen2.py` | патчи классов Qwen2, флаги, переход в packed-путь |
| `solution/kernels/cross_entropy.py` | CE-ядра и `FusedHeadCrossEntropy` |
| `solution/patches/metrics.py` | как сохраняются метрики TRL и rewind Soup без логитов |
| `solution/patches/storage.py`, `bnb.py`, `warmup.py` | E12/E17, NF4-путь, фоновая компиляция |
| `solution/test_ours.py`, `test_integration.py`, `test_kernels.py` | наши тесты (34 на GPU) |
| `harness/check_rules.py` | что именно проверяет жюри (читать, не менять) |
| `tools/run_variants.py`, `tools/summarize.py`, `tools/profile_phase2.py`, `tools/analyze_phase2.py` | наши инструменты замеров |
| `kaggle_notebook.ipynb` | ноутбук для T4 |

## 5. Запуск локально

Нужен Linux. Для настоящих чисел нужен T4; на другой GPU Soup идёт в bf16, это другой путь.

```bash
pip install "soup-cli[train]==0.77.0" "transformers==5.16.1" "peft==0.20.0" "trl==0.29.1" \
    "bitsandbytes==0.50.2" "accelerate==1.14.0" pytest
python task/prepare_data.py                      # data/train.jsonl, data/eval_public.jsonl
python -m pytest solution -q                     # GPU: 34 теста
TRITON_INTERPRET=1 python -m pytest solution -q  # без GPU: ядра в интерпретаторе Triton, малые формы
SOUP_APPLY_SOLUTION=1 python -m pytest tests -q  # 79 регрессионных тестов Soup с нашими патчами
```

В интерпретаторе Triton с numpy 2 может упасть `__index__` в `triton/runtime/interpreter.py`.
Локально это обходили правкой venv; на Kaggle проблемы нет.

## 6. Benchmark на Kaggle T4

1. Kaggle → Create → New Notebook → File → Import Notebook → `kaggle_notebook.ipynb`.
2. Settings: **Accelerator GPU T4 x2**, **Internet on**. Секрет `GITHUB_TOKEN` (или `GITHUB_TOKENS`):
   fine-grained токен только на этот репозиторий, Contents: Read-only. Токен никогда не печатать
   и не коммитить: ноутбук передаёт его только в заголовке одной команды `git clone`.
3. В первой ячейке `COMMIT` = ветка или sha, который проверяете. Run All занимает около 25 минут с `--repeats 2`.
4. Быстрые итерации (не официальный результат):
   - `python harness/run_task.py --only solution --out runs_try` — только ваш вариант;
   - `python tools/run_variants.py --base --tests --refs <ветка1> <ветка2> --out runs_var` — один
     base и несколько коммитов в одной сессии, с тестами в каждом worktree;
   - `python tools/profile_phase2.py --side solution --mode memory --out runs_prof` и затем
     `python tools/analyze_phase2.py runs_prof memory` — где находится пик памяти.
5. Официальный протокол для кандидата: `python harness/run_task.py --repeats 2`, затем
   `python harness/check_rules.py`, `python harness/score.py runs/result.json`, `python tools/summarize.py`.

Практика Kaggle:

- пишите вывод в файл (`> /kaggle/working/official.log 2>&1`): UI иногда теряет вывод ячеек;
- во время замеров не запускайте на GPU ничего другого (check 9 требует idle GPU);
- сессии истекают, после перезапуска заново выполняйте `pip install`;
- квота около 30 GPU-часов в неделю на аккаунт.

## 7. Как понять, что результат корректен

Вариант считается подтверждённым, только если на **одном** T4-прогоне выполнено всё:

1. `pytest solution` на GPU: 34 passed (или больше, если вы добавили тесты), 0 failed;
2. `harness/run_task.py --repeats 2` завершился без ошибок;
3. `harness/check_rules.py` печатает `ALL CHECKS PASSED` (10/10, включая 79 тестов Soup);
4. eval loss не выше base более чем на 0.5 % (у нас −0.000 %), доля наших ядер ≥ 5 %;
5. числа взяты из `runs/result.json` / `runs/checks.json` / `tools/summarize.py`, а не переписаны руками
   с экрана, и в отчёте указан точный sha.

Сравнительные прогоны `run_variants.py` годятся для отбора, но не для финальных цифр. Сравнивать
можно только отношения внутри одной сессии.

## 8. Правила, которые нельзя нарушать

Запрещено менять (это меняет задачу или измерение):

- модель, данные, батчи и их порядок, batch size, длину последовательности, число шагов;
- настройки LoRA (включая dropout), optimizer, learning rate и schedule;
- переключатели Soup (`backend: unsloth`, `gradient_checkpointing`, `activation_offloading`,
  `fast_lora`, `use_liger`, `use_cut_ce`, `packing`, `padding_free` и т. п.);
- выходы Soup: шаги, адаптер, метрики, `rewind.jsonl`;
- файлы `harness/`, `tests/`, `task/` и логику evaluation;
- trainable-параметры: адаптер должен остаться тем же LoRA.

Запрещено использовать:

- готовые kernel-библиотеки: unsloth, liger-kernel, xformers, flash-attn, flashinfer, torchao и
  остальной список в `harness/common.py`;
- установку пакетов во время прогона;
- копирование чужого кода ядер (идеи можно, с указанием источника);
- ядра, чей результат не используется обучением (busy work);
- CUDA graphs для наших ядер (harness их не видит).

Запрещено обходить измерение:

- другая GPU, фоновые процессы, другое поведение под замером или тестом;
- другие настройки аллокатора, подмена сохранённого адаптера, заранее собранные кэши компиляции;
- чтение скрытых строк и файлов вне репозитория и данных задачи;
- смешивание строк между батчами. Убирать паддинг внутри батча можно.

Командные правила:

- не делать force push и `git reset --hard`, не удалять чужие файлы и ветки;
- не печатать, не логировать и не коммитить токены и секреты;
- не выдавать непроверенный результат за подтверждённый;
- `main` и сдачу двигает только капитан.
