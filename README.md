# HuesV1Pro

Локальный экспериментальный разговорный генератор на PyTorch: небольшой трансформерный блок, маршрутизатор экспертов, словарь и сохраняемая локальная память.

> **Статус: эксперимент / alpha. Не production-ready.** В репозитории нет опубликованных воспроизводимых бенчмарков, набора оценки качества, мониторинга или гарантий безопасности ответов. Размер файла весов и число параметров сами по себе не означают качество модели. Проверьте релиз на своей машине до использования; не подключайте модель к критичным процессам и не передавайте ей секреты.

## Быстрый старт

Требования: Python 3.10+ и PyTorch 2.6+ (CPU-режим поддерживается кодом; установка PyTorch зависит от ОС и доступной аппаратуры).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
```

Скачайте `hues_v1_pro.pt` из [GitHub Releases](https://github.com/seee1313/HuesV1-/releases/tag/AI) и положите рядом с `HuesV1Pro.py`, затем запустите:

```bash
python HuesV1Pro.py
```

По умолчанию checkpoint читается и сохраняется как `hues_v1_pro.pt` в текущем каталоге. Путь можно задать явно:

```bash
HUESV1_MODEL_PATH=/path/to/hues_v1_pro.pt python HuesV1Pro.py
```

В Windows PowerShell:

```powershell
$env:HUESV1_MODEL_PATH = "C:\\models\\hues_v1_pro.pt"
python HuesV1Pro.py
```

Если файл весов отсутствует, программа создаёт новую случайно инициализированную модель — это **не** предобученная модель. Команды интерактивной оболочки: `/stats`, `/teach вопрос | ответ`, `/feed <путь>`, `/sleep`, `/exit`.

## Разработка и проверки

```bash
python -m unittest discover -s tests -v
python -m py_compile HuesV1Pro.py hues_v2/*.py tests/*.py
```

Тесты модели требуют установленного PyTorch.

## HuesV2 (следующее поколение, в разработке)

Проектная спецификация новой архитектуры (`511.56M` параметров под CPU/16 ГБ DDR4 + проверочный пресет `small` на `42.98M`) описана в [`ARCHITECTURE_V2.md`](ARCHITECTURE_V2.md), а реализация находится в пакете `hues_v2/`:

- `hues_v2/tokenizer.py` — lossless Byte-level BPE (`32k`, без `<unk>`);
- `hues_v2/tags.py` — 16 базовых якорных тегов (`#rust`, `#huesos`, `#russian`, ...) + 48 латентных;
- `hues_v2/stem.py` — невербальный Ствол мозга (`Prelude + Recurrent Core (MoR) + Coda + Coconut-ассоциации + 64 тега + Bridge`, без текстового словаря);
- `hues_v2/cortex.py` — Большая Кора (`GQA + Tag-Guided DeepSeekMoE` с Aux-Loss-Free балансировкой + `Residual SVD` ростом + лёгкий `Cortex-MTP` для Speculative Decoding);
- `hues_v2/engram.py` и `hues_v2/titans.py` — условная память O(1) (*Engram*) и онлайн-нейропамять по удивлению (*Titans LTM*);
- `hues_v2/apollo.py` и `hues_v2/sleep.py` — экономный оптимизатор *APOLLO* и 3-фазный сон с *Replay*, дедупликацией в SQLite/`zlib` и *Eval-гейтом* с откатом;
- `hues_v2/data_huesos.py` — фильтрация и структурная нарезка корпуса `HuesOS` без `third_party/` и табличного шума;
- `hues_v2/datasets.py` — конструктор сбалансированных датасетов (чистый русский + Rust/HuesOS, дедупликация строк и чанков, потоковая подгрузка с Википедии, GitHub и HuggingFace `datasets` в Google Colab, защита от утечек eval-строк бенчмарков);
- `hues_v2/baseline.py` — плотная модель сравнения `BaselineGPT` (SwiGLU + RoPE + GQA + RMSNorm), автоматически подгоняемая по числу активных или полных параметров `HuesV2`;
- `hues_v2/benchmark.py` — 2 независимых бенчмарка: **русский язык и грамотность** (held-out PPL/BPB, 40 минимальных орфографо-грамматических пар, проверка генерации) и **код на Rust** (held-out PPL/BPB, 32 минимальные синтаксические/borrow-пары, структурный разбор и опциональная проверка `rustc`);
- `hues_v2/trainer.py` и `hues_v2/chat.py` — потоковый тренировочный цикл с `Cosine LR + Val PPL`, 0-pad стрим-упаковкой (`--pack`), кэшем токенизации, сохранением/возобновлением состояния оптимизатора (`--save-opt`), `AMP` (`--device cuda/cpu`, `--amp`), `grad_checkpoint` для Ствола и Коры, `autotune` и интерактивный терминал (`/tags`, `/teach`, `/feed`, `/sleep`, `/stats`, `--device cuda`).

Быстрые команды:

```bash
python -m hues_v2 budget --preset small
python -m hues_v2 budget --preset 500m
python -m hues_v2 smoke

# 1. Сборка сбалансированного RU + Rust датасета (с защитой от утечек бенчмарков)
python -m hues_v2 prepare-dataset --out balanced_dataset.jsonl --ru-ratio 0.55 --download-ru 1500 --download-rust seee1313/HuesOS rust-lang/rustlings
# Для Colab / 500m (потоково из HuggingFace datasets + официальные учебники Rust на GitHub):
python -m hues_v2 prepare-dataset --out ds_500m.jsonl --ru-ratio 0.55 --max-chunks 60000 \
  --download-hf-ru 25000 --download-hf-chat 10000 \
  --download-rust rust-lang/book rust-lang/rust-by-example rust-lang/rustlings seee1313/HuesOS

# 2. Обучение Byte-BPE токенизатора и быстрая тренировка (--fast = --pack --cache-tok --mtp-every 3 --stem-loops 2)
python -m hues_v2 train-tok balanced_dataset.jsonl --out hues_v2_tokenizer.json --vocab-size 8192
python -m hues_v2 train balanced_dataset.jsonl --preset small --tok hues_v2_tokenizer.json --out hues_v2_small.pt --steps 2500 --batch-size 4 --lr 8e-4 --fast --threads 6

# 3. Оценка готового чекпоинта (и сравнение с BaselineGPT) на 2 бенчмарках
python -m hues_v2 bench --ckpt hues_v2_small.pt --tok hues_v2_tokenizer.json
python -m hues_v2 bench --ckpt hues_v2_small.pt --baseline baseline_small.pt --tok hues_v2_tokenizer.json --json-out bench_report.json

# 4. Спарринг-арена: обучение HuesV2 vs актив-матчевого BaselineGPT с одинаковым бюджетом и сравнение
python -m hues_v2 arena balanced_dataset.jsonl --preset small --tok hues_v2_tokenizer.json --steps 500 --batch-size 4 --fast --threads 6 --out-dir arena_runs --json-out arena_report.json

# 5. Подбор оптимальных --threads и --batch-size для вашего CPU/GPU
python -m hues_v2 autotune --preset small

python -m hues_v2 chat --preset small --ckpt hues_v2_small.pt --tok hues_v2_tokenizer.json
```

Для смешанного обучения (например, `HuesOS` + свой русский диалоговый `.jsonl` / `.txt`) `train-tok` и `train` также принимают несколько файлов подряд:

```bash
python -m hues_v2 prepare-huesos /path/to/HuesOS --out huesos_corpus.jsonl
python -m hues_v2 train-tok huesos_corpus.jsonl ru_dialogue.jsonl --out hues_v2_tokenizer.json --vocab-size 8192
python -m hues_v2 train huesos_corpus.jsonl ru_dialogue.jsonl --preset small --tok hues_v2_tokenizer.json --out hues_v2_small.pt --steps 2500 --batch-size 4 --lr 6e-4 --fast
```

Полезные флаги ускорения и отладки в `train` / `arena`:
- `--fast` — включает оптимальный ускоренный профиль (`--pack --cache-tok --mtp-every 3 --stem-loops 2`), сохраняя полную совместимость чекпоинтов;
- `--pack` / `--cache-tok` — упаковка коротких фрагментов без `<pad>`-потерь и кэш токенизированного корпуса в `.tokcache.*.pt`;
- `--mtp-every N` / `--stem-loops K` — вычисление тяжёлой MTP-головы раз в `N` шагов и настройка глубины рекурсии Ствола при обучении;
- `--device auto|cpu|cuda`, `--amp auto|bf16|fp16|none`, `--threads N`, `--opt apollo|adamw`, `--grad-checkpoint`, `--save-opt`, `--warmup-steps N`, `--max-seconds S`, `--compile`;
- `--micro-batch N` — режет батч на под-батчи по `N` последовательностей и копит градиенты (та же математика, в разы меньше VRAM под активации: именно это, а не размер модели, упирает T4 в `batch=1..2`);
- `--loss-chunk N` — сколько токенов за раз проецировать в 32K-словарь при подсчёте лосса (`-1` = пресетный дефолт `512`, `0` = старый режим с полным тензором логитов `[B*T, 32768]`). При `batch=4 × seq=512` это меняет пик с `~640 MiB` на `~160 MiB` **и работает на ~14% быстрее** на CPU за счёт кэша;
- `--freeze-stem-batches N` — держать Ствол замороженным первые `N` шагов (дешёвый разогрев, потом Ствол сам размораживается);
- `--val-fraction F` — доля чанков под валидацию (`0` полностью отключает eval: на ноутбуке для `500m` это экономит десятки минут);
- `--baseline` / `--baseline-match active|total` — обучение плотной модели сравнения `BaselineGPT` через единый `train` CLI.

### Почему обучение `500m` не должно занимать часы на T4

Три вещи исторически съедали время на T4 (`15 GB`, `fp16`), и все три исправлены:

| Что было | Что стало |
| --- | --- |
| Лосс строил тензор логитов `[B*T, 32768]` + `float32`-копию + буфер CE: при `batch=4 × seq=512` это `~640 MiB` на один шаг, поэтому приходилось ставить `batch=1..2`, а шаги были крошечные | `chunked_ce_loss` считает CE по `512` токенов сразу из скрытого состояния: пик `~160 MiB` (в 4 раза меньше), полный тензор логитов в обучении вообще не создаётся |
| `expert_bias` обновлялся **внутри** forward на каждом микро-батче: батч из 4 строк считался не как 4 отдельные строки, а `--grad-accum`/`--micro-batch` давали другую математику | Балансировка маршрутизатора применяется один раз за шаг оптимизатора, после backward (`begin_bias_window()` → `apply_pending_bias_update()`), поэтому накопление и микро-батчи эквивалентны |
| Каждый слой Коры делал `.item()` на энтропии роутера и каждые 5 шагов — полный `float(...)` на CUDA: ~24 синхронизации GPU за шаг | Энтропия остаётся тензором, лосс/метрики синхронизируются один раз за шаг |

Если сессия Colab всё-таки оборвалась: `--save-opt` кладёт состояние оптимизатора прямо в `<ckpt>.opt.pt` рядом с моделью, а `train --resume ckpt.pt` подхватывает его автоматически (включая `.opt.pt` из чекпоинта при `pretrain → SFT`), поэтому `val_ppl` не прыгает после возобновления. Если `--resume` указывает на несуществующий файл, CLI теперь падает с внятной ошибкой, а не начинает обучение с нуля молча.

> На CPU без AVX-512 BF16 (включая Ryzen 5 7430U / Zen 3) обучение пресета `small` в `FP32` (без `--bf16`) с `--fast` и `--threads 2` (подтверждено `autotune`) работает заметно быстрее `BF16`, а для `500m`/`1b` на Colab T4 CUDA используйте `--device cuda --amp fp16 --grad-checkpoint --save-opt`. По умолчанию в `chat` используется `--no-repeat-ngram 3 --rep-penalty 1.08 --freq-penalty 0.0`.

## HuesV2.1: маршрутизация «фейсконтроль»

Старый роутер HuesV2.0 (top-k softmax) никуда не делся — он вызывается по умолчанию и заархивирован дословно в `hues_v2/archive/moe_topk.py` (тот код, что уехал в PR #13). Новый режим включается флагом.

| | HuesV2.0 (по умолчанию) | HuesV2.1 `--routing sigmoid_threshold` |
| --- | --- | --- |
| Сколько экспертов на токен | ровно `top_k` | сколько решили сами эксперты (0..`--gate-k-max`) |
| Решение | мягкий softmax, все эксперты конкурируют | каждый эксперт сам считает `σ(Gate_e(x) + TagPrior_e − b_e)` и берёт токен при `> 0.5` |
| `b_e` | балансировка DeepSeek (sign-rule) | **и порог, и контроллер**: эксперт перегружен → `b_e` растёт, эксперт голодает → `b_e` падает |
| Пропущенный эксперт | всегда выполняется | **не выполняется вообще** (компактная упаковка пар «токен-эксперт») |

Три вещи, без которых наивная формулировка не работает, и что с ними сделано:

1. **Старт с `b_e = 0` включал бы ~половину экспертов.** `σ(0) = 0.5`, то есть ~11 из 22 — это в 5.5 раза больше FLOPs, чем top-2. Поэтому пороги калибруются по первому батчу (квантиль + бисекция по реальному правилу приёма) под `--experts-per-token`.
2. **`b_e` не входит в вес выхода**, только в решение о приёме (как bias у DeepSeek-V3): иначе недифференцируемый контроллер масштабировал бы лосс. Вес — `softmax(z)` по принятым экспертам.
3. **Решение строго per-token.** Никакого capacity factor и поквантильных решений по батчу: prefill на 512 токенов и decode на 1 токен маршрутизируются одинаково, иначе генерация в чате расходится с обучением.

Честные ограничения, измеренные на `bench_routing --preset small`:
- контролировать среднее число экспертов во время обучения трудно: пока роутер специализируется, `ept` уезжает (замерено 1.4–2.2 при цели 1.5), потому что порог — глобальный скаляр, а распределение `z` меняется. Гейн `--gate-bias-lr` (дефолт `0.3`) и warm-up `--gate-warmup-steps` (дефолт `50`) это сдерживают, но не устраняют;
- выигрыш по скорости появляется только там, где пропуск эксперта — реальное время (CPU/ноутбук, упирающийся в DDR4). На GPU мелкие GEMM'ы всё равно добиваются паддингом: экономия FLOPs не равна экономии wall-clock;
- VRAM не уменьшается: все эксперты остаются резидентными, экономится чтение на токен.

Замер A/B (одинаковые веса, одинаковые данные, `small`, 60 шагов, seq 192):

```
python -m hues_v2.bench_routing --preset small --steps 60 --seq-len 192 --experts-per-token 1.5
```

Метрики в логе обучения в новом режиме: `ept` (экспертов на токен фактически), `cover` (доля токенов, которых принял хоть один эксперт), `cv` (разброс загрузки экспертов).

### Исправления контроллера `b_e` (после релиза 2.1)

Три «тихих» бага делали замеры выше нерелевантными для реального обучения — `bench_routing`
вызывал модель напрямую и работал, а `train` нет:

1. **Контроллер вообще не запускался в `train`.** `HuesV2Trainer._forward_step` передавал в
   `HuesV2Cortex.forward` флаг `update_moe_bias and not self._defer_moe_bias`, то есть всегда
   `False`, а `cortex.forward` на `update_moe_bias=False` очищал окно, только что открытое
   `begin_bias_window()`. Итог: `apply_pending_bias_update()` был no-op, `expert_gate_b`
   замирал после прогрева, а `expert_bias` (2.0) не двигался никогда. Замер (`small`, 150 шагов,
   цель `2.0`): **ept по слоям `[4.0, 4.0, 3.98, 3.05, 4.0, 4.0]`** вместо `~2.0`, то есть модель
   считала почти вдвое больше экспертов, чем просили, и упиралась в `gate_k_max`. После фикса —
   среднее `1.99` при цели `2.0`.
2. **Пороги перекалибровывались при загрузке чекпоинта.** `_needs_calibration` не входит в
   `state_dict`, поэтому свежезагруженная модель 2.1 переподбирала `b_e` на первом же батче
   чата/оценки (замер: `|Δb|` до `0.97`, `ept` `0.88 → 1.15`). Теперь калибровка включена только в
   режиме `train` и сбрасывается при загрузке: чекпоинт считается авторитетным.
3. **Сон не обновлял роутер.** Replay-шаги передавали `update_moe_bias=True`, но окно не
   открывали и `apply_pending_bias_update()` не вызывали — теперь открывают и применяют.

Контрольная A/B на реальном тексте (пресет `small`, 300 шагов, одинаковый seed/данные):
`topk k=2` → `val_ppl 458.9`; `threshold t=2.0` → `457.0`; `threshold t=1.5` → `461.1`
(меньше экспертов на токен — ожидаемо хуже). То есть после фикса 2.1 больше не отстаёт от 2.0,
а при равном числе экспертов немного впереди.

## Безопасность и сохранения

- Checkpoint загружается через `torch.load(..., weights_only=True)`, а ошибки загрузки не маскируются созданием новой модели. Это снижает риск исполнения произвольного Python-кода из файла, но не заменяет проверку происхождения и целостности файла.
- Сохранение выполняется во временный файл с последующей атомарной заменой, чтобы прерывание записи с меньшей вероятностью повредило предыдущий checkpoint.
- Загрузка больше не выполняет случайную перенастройку эмбеддингов и маршрутизатора: веса при старте должны оставаться такими, какими были сохранены.
- Перед обновлением или обучением делайте резервную копию checkpoint. Не загружайте pickle/checkpoint из неизвестных источников.

## Текущие ограничения

Токенизатор — простой словарный, а генерация и извлечение памяти содержат эвристики. Это пока не сопоставимо с современными production LLM. Для следующего этапа нужны проверяемый датасет и лицензии на него, формализованный eval-набор, контроль качества/регрессий, документированный формат checkpoint и API с лимитами и обработкой ошибок.
