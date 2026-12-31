from pathlib import Path

import wfdb

from config import DATA_DIR


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    wfdb.dl_database("mitdb", str(DATA_DIR))
    print(f"MIT-BIH 数据已下载到：{DATA_DIR}")


if __name__ == "__main__":
    main()
