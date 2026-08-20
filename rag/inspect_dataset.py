import duckdb


DATASET_PATH = (
    "hf://datasets/ai4bharat/MSMARCO-XI/"
    "train/hintrain.parquet"
)


def main():
    connection = duckdb.connect()

    print("INSPECTING PASSAGE STRUCTURE...\n")

    result = connection.execute(
        f"""
        SELECT
            query_id,
            query,
            Eng_Query
        FROM '{DATASET_PATH}'
        LIMIT 1
        """
    ).fetchone()

    for i, row in enumerate(result, start=1):

        # query_id, query, eng_query, selected, translated, english = row
        print(type(row))
        print(row)
        # print(f"========== RECORD {i} ==========")
        # print("Query ID:", query_id)
        # print("Hindi Query:", query)
        # print("English Query:", eng_query)

        # print("\nNumber of passages:", len(translated))

        # for j in range(len(translated)):
        #     print(f"\n--- Passage {j + 1} ---")
        #     print("Selected:", selected[j])
        #     print("Hindi:", translated[j])
        #     print("English:", english[j])

        print("\n")

    connection.close()


if __name__ == "__main__":
    main()
