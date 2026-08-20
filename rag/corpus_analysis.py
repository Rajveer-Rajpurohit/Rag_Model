import duckdb


DATASET_PATH = (
    "hf://datasets/ai4bharat/MSMARCO-XI/"
    "train/hintrain.parquet"
)


def main():
    connection = duckdb.connect()

    print("ANALYZING MSMARCO-XI CORPUS...\n")

    query = f"""
        SELECT
            COUNT(*) AS total_rows,

            SUM(
                len(passages.Translated_passages)
            ) AS total_passages,

            SUM(
                len(
                    list_filter(
                        passages.is_selected,
                        x -> x = 1
                    )
                )
            ) AS selected_passages

        FROM '{DATASET_PATH}'
    """

    result = connection.execute(query).fetchone()

    print("Total rows:", result[0])
    print("Total passages:", result[1])
    print("Selected passages:", result[2])

    connection.close()


if __name__ == "__main__":
    main()
