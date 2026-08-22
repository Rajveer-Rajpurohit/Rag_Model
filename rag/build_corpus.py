import duckdb
import json
from pathlib import Path


DATASET_PATH = "data/raw/hintrain.parquet"

SAMPLE_SIZE = 50_000

OUTPUT_PATH = Path(
    "data/processed/retrieval_source_50k.jsonl"
)


def main():
    print("=" * 60)
    print("BUILDING RETRIEVAL SOURCE CORPUS")
    print("=" * 60)

    connection = duckdb.connect()

    query = f"""
        SELECT
            query_id,
            query,
            Eng_Query,
            Answer,
            Eng_Answer,
            query_type,
            source_lang,
            target_lang,
            passages.Translated_passages,
            passages.English_passages,
            passages.is_selected
        FROM '{DATASET_PATH}'
        LIMIT {SAMPLE_SIZE}
    """

    print(f"Fetching {SAMPLE_SIZE:,} rows from local Parquet...")

    rows = connection.execute(query).fetchall()

    print(f"Rows fetched: {len(rows):,}")

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    total_passages = 0
    total_selected = 0
    total_non_selected = 0
    rows_with_selected = 0
    rows_without_selected = 0

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        for row in rows:

            query_id = row[0]
            query_text = row[1]
            eng_query = row[2]
            answer = row[3]
            eng_answer = row[4]
            query_type = row[5]
            source_lang = row[6]
            target_lang = row[7]

            translated_passages = row[8]
            english_passages = row[9]
            is_selected = row[10]

            selected_count = 0

            passages = []

            for i in range(len(is_selected)):

                selected = int(is_selected[i])

                passage = {
                    "passage_id": i,
                    "hindi": translated_passages[i],
                    "english": english_passages[i],
                    "is_selected": selected
                }

                passages.append(passage)

                total_passages += 1

                if selected == 1:
                    total_selected += 1
                    selected_count += 1
                else:
                    total_non_selected += 1

            if selected_count > 0:
                rows_with_selected += 1
            else:
                rows_without_selected += 1

            record = {
                "query_id": query_id,
                "query": query_text,
                "eng_query": eng_query,
                "answer": answer,
                "eng_answer": eng_answer,
                "query_type": query_type,
                "source_lang": source_lang,
                "target_lang": target_lang,
                "passages": passages
            }

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    connection.close()

    print()
    print("=" * 60)
    print("CORPUS BUILD COMPLETE")
    print("=" * 60)
    print(f"Rows written:                 {len(rows):,}")
    print(f"Rows with selected passage:   {rows_with_selected:,}")
    print(f"Rows without selected:        {rows_without_selected:,}")
    print(f"Total passages:               {total_passages:,}")
    print(f"Selected passages:            {total_selected:,}")
    print(f"Non-selected passages:        {total_non_selected:,}")
    print()
    print(f"Output file:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
