# Standalone MovieLens practicals

Each Python file is self-contained. Use any one script with the original
MovieLens Latest Small `ratings.csv` and `movies.csv`. Python 3.11 or 3.12 is
recommended. The dataset is available from
[GroupLens](https://grouplens.org/datasets/movielens/latest/).

## Install packages once on Windows

In the folder containing `requirements.txt`, open Command Prompt and run:

```bat
py -m pip install -r requirements.txt
```

For practicals 7 and 8, also install CPU PyTorch:

```bat
py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Run a practical

Copy the chosen Python file into the folder containing both MovieLens CSV files.
From that folder, run the script by name:

```bat
py practical_01_user_cf.py
```

To keep the scripts and dataset in separate folders, run this from the script
folder with the path to your extracted MovieLens folder:

```bat
py practical_01_user_cf.py --data "C:\Users\Aayush\Downloads\ml-latest-small (1)"
```

Substitute the filename for whichever practical you want to run. Use
`python` in place of `py` if that is your Python command. Scripts also look
for a folder named `ml-latest-small` beside the script or in the working
directory. Options include `--items 300` for a smaller catalog and
`--epochs 2` for a shorter run in practicals 7 and 8.
