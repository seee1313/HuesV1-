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
- `hues_v2/trainer.py` и `hues_v2/chat.py` — потоковый тренировочный цикл с `Cosine LR + Val PPL` и интерактивный терминал (`/tags`, `/teach`, `/feed`, `/sleep`, `/stats`).

Быстрые команды:

```bash
python -m hues_v2 budget --preset small
python -m hues_v2 budget --preset 500m
python -m hues_v2 smoke
python -m hues_v2 prepare-huesos /path/to/HuesOS --out huesos_corpus.jsonl
python -m hues_v2 train-tok huesos_corpus.jsonl --out hues_v2_tokenizer.json --vocab-size 8192
python -m hues_v2 train huesos_corpus.jsonl --preset small --tok hues_v2_tokenizer.json --out hues_v2_small.pt --steps 2500 --batch-size 4 --lr 6e-4
python -m hues_v2 chat --preset small --ckpt hues_v2_small.pt --tok hues_v2_tokenizer.json
```

Для смешанного обучения (например, `HuesOS` + свой русский диалоговый `.jsonl` / `.txt`) `train-tok` и `train` принимают несколько файлов подряд:

```bash
python -m hues_v2 train-tok huesos_corpus.jsonl ru_dialogue.jsonl --out hues_v2_tokenizer.json --vocab-size 8192
python -m hues_v2 train huesos_corpus.jsonl ru_dialogue.jsonl --preset small --tok hues_v2_tokenizer.json --out hues_v2_small.pt --steps 2500 --batch-size 4 --lr 6e-4
```

> На CPU без AVX-512 BF16 (включая Ryzen 5 7430U / Zen 3) обучение пресета `small` в `FP32` (без `--bf16`) работает ~в 2 раза быстрее и помещается в ~200 МБ RAM; флаг `--bf16` нужен только для экономии RAM на крупной модели (`500m`). Корпус `HuesOS` занимает ~5.8M токенов (поэтому 600 шагов при `batch_size=4` покрывают лишь ~10% одной эпохи; для связной речи нужно ~2500+ шагов или больше при сходимости с нуля). По умолчанию в `chat` используется `--no-repeat-ngram 3 --rep-penalty 1.08 --freq-penalty 0.0`.

## Безопасность и сохранения

- Checkpoint загружается через `torch.load(..., weights_only=True)`, а ошибки загрузки не маскируются созданием новой модели. Это снижает риск исполнения произвольного Python-кода из файла, но не заменяет проверку происхождения и целостности файла.
- Сохранение выполняется во временный файл с последующей атомарной заменой, чтобы прерывание записи с меньшей вероятностью повредило предыдущий checkpoint.
- Загрузка больше не выполняет случайную перенастройку эмбеддингов и маршрутизатора: веса при старте должны оставаться такими, какими были сохранены.
- Перед обновлением или обучением делайте резервную копию checkpoint. Не загружайте pickle/checkpoint из неизвестных источников.

## Текущие ограничения

Токенизатор — простой словарный, а генерация и извлечение памяти содержат эвристики. Это пока не сопоставимо с современными production LLM. Для следующего этапа нужны проверяемый датасет и лицензии на него, формализованный eval-набор, контроль качества/регрессий, документированный формат checkpoint и API с лимитами и обработкой ошибок.
