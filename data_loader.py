import os
import logging
import pandas as pd
from glob import glob

def load_data(path: str, sample_rows: int | None = None) -> pd.DataFrame:
    """
    从指定路径加载所有CSV文件，合并为一个DataFrame，并清理列名。

    Args:
        path (str): 包含CSV文件的数据目录路径。

    Returns:
        pd.DataFrame: 合并后的数据。
    """
    csv_files = glob(os.path.join(path, "*.csv"))
    df_list = []
    if sample_rows and sample_rows > 0:
        remaining = sample_rows
        for filename in csv_files:
            for chunk in pd.read_csv(filename, encoding='latin1', chunksize=min(100000, remaining)):
                df_list.append(chunk)
                remaining -= len(chunk)
                loaded = sample_rows - remaining
                logging.info(f"Loaded {loaded}/{sample_rows} rows")
                if remaining <= 0:
                    break
            if remaining <= 0:
                break
        if remaining > 0 and df_list:
            logging.info(f"Requested {sample_rows} rows, loaded {sample_rows - remaining} rows")
    else:
        for filename in csv_files:
            logging.info(f"Reading {filename}")
            df_list.append(pd.read_csv(filename, encoding='latin1'))

    df = pd.concat(df_list, ignore_index=True)
    df.columns = df.columns.str.strip()
    return df
