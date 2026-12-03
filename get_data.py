import urllib.request
import pandas as pd

def download_and_convert(url, arff_file, csv_file):
    print(f"{csv_file} 다운로드 및 변환 중...")
    urllib.request.urlretrieve(url, arff_file)
    cols = []
    data_start = 0
    with open(arff_file, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line_strip = line.strip()
            if line_strip.lower().startswith("@attribute"):
                col_name = line_strip.split()[1].strip("'\"")
                cols.append(col_name)
            elif line_strip.lower() == "@data":
                data_start = i + 1
                break
    df = pd.read_csv(arff_file, skiprows=data_start, names=cols, quotechar="'")
    df.to_csv(csv_file, index=False)
    print(f"완료! {csv_file} -> {df.shape}")

download_and_convert("https://www.openml.org/data/v1/download/20649148/freMTPL2freq.arff", "freMTPL2freq.arff", "freMTPL2freq.csv")
download_and_convert("https://www.openml.org/data/v1/download/20649149/freMTPL2sev.arff", "freMTPL2sev.arff", "freMTPL2sev.csv")
