import pandas as pd

def load_data(file_path):

    df = pd.read_csv(
        file_path,
        sep="\t",
        header=None
    )

    df = df.iloc[:, :2]

    df.columns = [
        "text",
        "label"
    ]

    return df