# ChatBot Transformer

[Русская версия](#русская-версия) | [English Version](#english-version)

---

## Русская версия

### Навигация

- [Обзор](#обзор)
- [Что делает проект](#что-делает-проект)
- [Стек](#стек)
- [Структура проекта](#структура-проекта)
- [Датасет](#датасет)
- [Установка](#установка)
- [Обучение](#обучение)
- [Инференс](#инференс)
- [Что не хранится в Git](#что-не-хранится-в-git)
- [Зачем этот проект в портфолио](#зачем-этот-проект-в-портфолио)

### Обзор

`ChatBot Transformer` - учебный NLP-проект на `PyTorch`, в котором реализован собственный `seq2seq Transformer` для генерации ответов на русском языке.

Изначально проект был собран в формате ноутбука, после чего структура была приведена к более удобному виду для GitHub: код модели, обучение и инференс вынесены в отдельные Python-модули и скрипты.

### Что делает проект

- обучает `encoder-decoder Transformer` для диалоговой генерации;
- обучает `BPE tokenizer` на корпусе диалогов;
- сохраняет чекпойнты модели локально;
- позволяет запускать генерацию ответа из сохраненной модели.

### Стек

- `Python`
- `PyTorch`
- `Hugging Face Datasets`
- `tokenizers`
- `pandas`

### Структура проекта

```text
src/chatbot_transformer/
  config.py
  data.py
  model.py
  train.py
  inference.py

scripts/
  train.py
  chat.py

notebooks/
  edu.ipynb

checkpoints/
  .gitkeep
```

### Датасет

- Источник: `Den4ikAI/russian_dialogues`
- Базовый сплит в скрипте обучения: `train[:300000]`

При необходимости для загрузки датасета может понадобиться токен `Hugging Face`.

### Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Обучение

Пример запуска обучения:

```bash
python scripts/train.py --dataset-split "train[:50000]" --epochs 3
```

Что создается во время обучения:

- токенайзер: `artifacts/tokenizer.json`
- чекпойнты модели: `checkpoints/`

### Инференс

Пример запуска генерации ответа:

```bash
python scripts/chat.py --checkpoint checkpoints/transformer_epoch_3.pt --prompt "Привет, как дела?"
```

### Что не хранится в Git

В репозитории специально не хранятся:

- большие веса модели;
- временные артефакты обучения;
- системные и IDE-файлы.

Для публикации весов лучше использовать:

- `GitHub Releases`
- `Hugging Face Hub`
- `Git LFS`

### Зачем этот проект в портфолио

Проект не претендует на исследовательскую новизну, но хорошо показывает базовые инженерные навыки в ML:

- реализация архитектуры Transformer;
- подготовка данных;
- обучение токенайзера;
- организация train/inference pipeline;
- оформление учебного проекта в структуру, пригодную для GitHub.

---

## English Version

### Navigation

- [Overview](#overview)
- [What The Project Does](#what-the-project-does)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Installation](#installation)
- [Training](#training)
- [Inference](#inference)
- [What Is Not Stored In Git](#what-is-not-stored-in-git)
- [Portfolio Value](#portfolio-value)

### Overview

`ChatBot Transformer` is an educational NLP project built with `PyTorch`. It implements a custom `seq2seq Transformer` for Russian dialogue response generation.

The project started as a notebook-based experiment and was later reorganized into a cleaner GitHub-friendly structure with separate modules for the model, training, and inference.

### What The Project Does

- trains an `encoder-decoder Transformer` for dialogue generation;
- trains a `BPE tokenizer` on a dialogue corpus;
- saves model checkpoints locally;
- runs response generation from a saved checkpoint.

### Tech Stack

- `Python`
- `PyTorch`
- `Hugging Face Datasets`
- `tokenizers`
- `pandas`

### Project Structure

```text
src/chatbot_transformer/
  config.py
  data.py
  model.py
  train.py
  inference.py

scripts/
  train.py
  chat.py

notebooks/
  edu.ipynb

checkpoints/
  .gitkeep
```

### Dataset

- Source: `Den4ikAI/russian_dialogues`
- Default training split: `train[:300000]`

A `Hugging Face` token may be required depending on access conditions and local setup.

### Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Training

Example training command:

```bash
python scripts/train.py --dataset-split "train[:50000]" --epochs 3
```

Artifacts produced during training:

- tokenizer: `artifacts/tokenizer.json`
- model checkpoints: `checkpoints/`

### Inference

Example inference command:

```bash
python scripts/chat.py --checkpoint checkpoints/transformer_epoch_3.pt --prompt "Привет, как дела?"
```

### What Is Not Stored In Git

The repository intentionally excludes:

- large model weights;
- temporary training artifacts;
- system and IDE files.

Recommended places for publishing weights:

- `GitHub Releases`
- `Hugging Face Hub`
- `Git LFS`

### Portfolio Value

This project is not research-grade, but it is still useful as a portfolio repository because it demonstrates:

- Transformer architecture implementation;
- dataset preprocessing;
- tokenizer training;
- train/inference pipeline design;
- turning a learning project into a cleaner GitHub-ready repository.
