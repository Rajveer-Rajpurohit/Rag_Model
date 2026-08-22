import json
from pathlib import Path
import statistics


INPUT_PATH = Path(
    "data/processed/retrieval_source_50k.jsonl"
)


def main():
    print("=" * 60)
    print("ANALYZING RETRIEVAL PASSAGES")
    print("=" * 60)

    hindi_lengths = []
    english_lengths = []

    total_passages = 0
    selected_passages = 0
    non_selected_passages = 0
    empty_passages = 0

    with open(
        INPUT_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            record = json.loads(line)

            for passage in record["passages"]:

                hindi = passage["hindi"] or ""
                english = passage["english"] or ""

                if not hindi.strip() and not english.strip():
                    empty_passages += 1
                    continue

                total_passages += 1

                if passage["is_selected"] == 1:
                    selected_passages += 1
                else:
                    non_selected_passages += 1

                hindi_lengths.append(len(hindi))
                english_lengths.append(len(english))

    print()
    print(f"Total passages:        {total_passages:,}")
    print(f"Selected passages:     {selected_passages:,}")
    print(f"Non-selected passages: {non_selected_passages:,}")
    print(f"Empty passages:        {empty_passages:,}")

    print()
    print("HINDI CHARACTER LENGTH")
    print(f"Minimum:  {min(hindi_lengths):,}")
    print(f"Maximum:  {max(hindi_lengths):,}")
    print(f"Mean:     {statistics.mean(hindi_lengths):,.2f}")
    print(f"Median:   {statistics.median(hindi_lengths):,.2f}")

    print()
    print("ENGLISH CHARACTER LENGTH")
    print(f"Minimum:  {min(english_lengths):,}")
    print(f"Maximum:  {max(english_lengths):,}")
    print(f"Mean:     {statistics.mean(english_lengths):,.2f}")
    print(f"Median:   {statistics.median(english_lengths):,.2f}")


if __name__ == "__main__":
    main()
