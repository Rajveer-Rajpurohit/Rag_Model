import duckdb


DATASET_PATH = "data/raw/hintrain.parquet"

def main():
    print("CONNECTING TO MSMARCO-XI HINDI TRAIN DATA......")

    connection = duckdb.connect()

    print("\nSTEP 1: Checking dataset schema...")

    schema = connection.execute(
        f"DESCRIBE SELECT * FROM '{DATASET_PATH}'"
    ).fetchall()

    print("\nColumns:")
    for column in schema:
        print(column)

    print("\nSTEP 2: Fetching row count...")

    row_count = connection.execute(
        f"SELECT COUNT(*) FROM '{DATASET_PATH}'"
    ).fetchone()[0]

    print("Total rows:", row_count)

    print("\nSTEP 3: Fetching ONE record...")

    record = connection.execute(
        f"SELECT * FROM '{DATASET_PATH}' LIMIT 1"
    ).fetchone()

    print("\nFirst record:")
    print(record)

    connection.close()


if __name__ == "__main__":
    main()