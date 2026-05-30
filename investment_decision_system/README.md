# Система поддержки инвестиционных решений на фондовом рынке

Прототип разработан для выпускной квалификационной работы по теме:
«Использование методов машинного обучения и экспертных систем для прогнозирования и автоматизированного принятия инвестиционных решений на фондовом рынке».

Программа загружает исторические свечи Московской биржи через MOEX ISS API, рассчитывает технические признаки, прогнозирует доходность следующего периода с помощью LSTM и Random Forest, оценивает риск через GARCH(1,1) и формирует рекомендацию `BUY`, `HOLD` или `SELL`.

Важно: это учебный исследовательский проект, а не инвестиционная рекомендация.

## Возможности

- загрузка данных MOEX по тикерам `SBER`, `GAZP`, `LKOH`, `ROSN`, `YDEX`, `YNDX`;
- гибридный источник данных: локальные CSV/Parquet из Kaggle + дозагрузка недостающего периода через MOEX ISS;
- интервалы: 1 час, 4 часа, 1 день;
- период анализа: от 180 дней до 5 лет;
- 4-часовой интервал строится ресемплингом из часовых свечей, так как стандартные интервалы MOEX ISS включают 1 час и 1 день, но не 4 часа;
- признаки: `Close`, `Volume`, `Lag1`, `Lag2`, `MA5`, `MA20`, `Return`, `Volatility`, `RSI`, `MACD`, полосы Боллинджера;
- целевая переменная: `Target = Return.shift(-1)`;
- модели: LSTM и Random Forest;
- риск: прогноз волатильности GARCH(1,1), с резервным расчетом по исторической волатильности;
- экспертная система рекомендаций;
- Streamlit-интерфейс с графиками, метриками и журналом прогнозов.

## Структура проекта

```text
investment_decision_system/
  app.py
  requirements.txt
  requirements-minimal.txt
  run_app.bat
  src/investment_advisor/
    config.py
    data_loader.py
    expert_system.py
    features.py
    metrics.py
    models.py
    pipeline.py
    risk.py
    storage.py
  tests/
    test_expert_system.py
    test_features.py
```

## Запуск

```powershell
cd /d D:\Ai\investment_decision_system
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Если TensorFlow устанавливается тяжело или нужен быстрый запуск только с Random Forest:

```powershell
pip install -r requirements-minimal.txt
streamlit run app.py
```

В этом режиме LSTM будет недоступна до установки TensorFlow, но Random Forest, GARCH, экспертная система и интерфейс будут работать.

## Источники данных

Основной онлайн-источник данных: Московская биржа, MOEX ISS API.

Используемый endpoint свечей:

```text
https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/securities/{TICKER}/candles.json
```

Справочник интервалов свечей:

```text
https://iss.moex.com/iss/index.json?iss.only=durations
```

### Использование Kaggle-датасета

Если есть датасет котировок с Kaggle до марта 2026 года, положите CSV или Parquet-файлы в папку:

```text
D:\Ai\investment_decision_system\data\kaggle
```

Приложение поддерживает:

- один общий файл с колонкой тикера `SECID`, `Ticker` или `Symbol`;
- отдельные файлы по тикерам, например `SBER.csv`, `GAZP.csv`, `LKOH.csv`;
- стандартные колонки `Date/TRADEDATE`, `Open`, `High`, `Low`, `Close`, `Volume`.

В интерфейсе выберите источник `Kaggle + MOEX`. Тогда система сначала возьмет локальную историю из Kaggle, а через MOEX ISS запросит только недостающие даты после последней локальной свечи.

Для дневных свечей можно использовать весь 5-летний период. Для интервалов `1 час` и `4 часа` лучше иметь локальную интрадей-историю из Kaggle: прямой запрос нескольких лет часовых свечей через MOEX ISS слишком медленный и нестабильный.

Для скачивания через Kaggle CLI можно использовать такой шаблон:

```powershell
kaggle datasets download -d <owner>/<dataset-slug> -p D:\Ai\investment_decision_system\data\kaggle --unzip
```

## Метрики

Программа рассчитывает:

- MAE;
- RMSE;
- MAPE;
- Direction Accuracy;
- R2.

## Экспертные правила

Базовые правила:

- если прогнозируемая доходность выше `+2%` и риск не превышает порог, рекомендация `BUY`;
- если прогнозируемая доходность ниже `-2%` и риск не превышает порог, рекомендация `SELL`;
- если доходность находится в диапазоне от `-2%` до `+2%`, рекомендация `HOLD`;
- если волатильность выше допустимого уровня риска, рекомендация `HOLD`.

Пороги можно менять в интерфейсе перед расчетом.
