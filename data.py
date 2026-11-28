from datasets import load_dataset

def get_data():
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")

    ds = ds.shuffle().select(range(100))

    return ds

