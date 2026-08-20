import duckdb


DATASET_PATH = "data/raw/hintrain.parquet"


def main():
    connection = duckdb.connect()

    print("LOCAL MSMARCO-XI ANALYSIS")
    print("=" * 50)

    print("\n1. Total rows")

    total_rows = connection.execute(
        f"SELECT COUNT(*) FROM '{DATASET_PATH}'"
    ).fetchone()[0]

    print("Total rows:", total_rows)

    print("\n2. Passage count per row")

    passage_stats = connection.execute(
        f"""
        SELECT
            MIN(len(passages.Translated_passages)),
            MAX(len(passages.Translated_passages)),
            AVG(len(passages.Translated_passages))
        FROM '{DATASET_PATH}'
        """
    ).fetchone()

    print("Minimum passages:", passage_stats[0])
    print("Maximum passages:", passage_stats[1])
    print("Average passages:", passage_stats[2])

    print("\n3. Selected passage count in first 1000 rows")

    selected_stats = connection.execute(
        f"""
        SELECT
            SUM(
                len(
                    list_filter(
                        passages.is_selected,
                        x -> x = 1
                    )
                )
            )
        FROM (
            SELECT passages
            FROM '{DATASET_PATH}'
            LIMIT 1000
        )
        """
    ).fetchone()[0]

    print("Selected passages:", selected_stats)

    connection.close()


if __name__ == "__main__":
    main()
