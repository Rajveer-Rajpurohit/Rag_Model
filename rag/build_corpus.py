import duckdb
import json
from pathlib import Path

DATASET_PATH = "data/raw/hintrain.parquet"

SAMPLE_SIZE = 10000

OUTPUT_PATH = Path("data/processed/corpus_sample.jsonl")


def main():
    print("BUILDING CONTROLLED CORPUS....")

    connection = duckdb.connect()

    query = f"""
        SELECT
            query_id,
            query,
            Eng_Query,
            Answer,
            Eng_Answer,
            passages.Translated_passages,
            passages.English_passages,
            passages.is_selected
        FROM '{DATASET_PATH}'
        LIMIT {SAMPLE_SIZE}
    """

    print(f"Fetching {SAMPLE_SIZE} rows.......")

    rows = connection.execute(query).fetchall()

    print(f"Rows Fetched : {len(rows)}")

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        for row in rows:

            query_id = row[0]
            query = row[1]
            eng_query = row[2]
            answer = row[3]
            eng_answer = row[4]

            translated_passages = row[5]
            english_passages = row[6]
            is_selected = row[7]

            selected_passages = []

            for i in range(len(is_selected)):

                if is_selected[i] == 1:

                    selected_passages.append({
                        "hindi": translated_passages[i],
                        "english": english_passages[i],
                        "is_selected": 1
                    })

            record = {
                "query_id": query_id,
                "query": query,
                "eng_query": eng_query,
                "answer": answer,
                "eng_answer": eng_answer,
                "selected_passages": selected_passages
            }

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    connection.close()
    print("Corpus Saved to : ")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
