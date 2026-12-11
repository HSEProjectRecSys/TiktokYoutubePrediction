# Данные Shofo

| Файл | Содержимое |
|---|---|
| `metadata.parquet` | Исходные метаданные 57 960 видео из [Shofo](https://huggingface.co/datasets/Shofo/shofo-tiktok-general-small/blob/93625fe8042be012276b2d88fd27860c4ee68200/metadata.parquet). Файл хранится через Git LFS. |
| `embeddings/` | Три массива MiniLM (надписи, описания и хэштеги) с файлами идентификаторов и архив CLIP для 4 514 видео. [Исходные экспорты](https://github.com/HSEProjectRecSys/TiktokYoutubePrediction/tree/e1707d064baad8dd68a5cb9c1426c125eb030758) |
| `eda_shofo.parquet` | Финальная таблица `eda_df` из [EDA_shofo](../EDA/EDA_shofo.ipynb). Содержит `video_id`, 1 667 признаков и `play_count` для 4 514 видео в порядке исходных метаданных. |
| `shofo_tabular.parquet` | Вход табличного бейзлайна для всех 57 960 видео: 20 признаков и `play_count`, индекс — `video_id`. |
| `shofo_text.parquet` | Описание с хэштегами, очищенные надписи и транскрипт для TF-IDF, с тем же индексом. Словарь обучается после разбиения в [ноутбуке моделей](../baseline/ridge_lightgbm.ipynb). |

В `eda_shofo.parquet` столбцы `0`–`1151` содержат три блока MiniLM по 384 координаты в порядке «надписи, описание, хэштеги». Столбцы `1152`–`1154` — индикаторы наличия этих полей. Столбцы `video_emb_0`–`video_emb_511` содержат векторы CLIP.
