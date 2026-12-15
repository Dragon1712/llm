import torch
import os

files = [
    "./cache/wikitext2_256_2048_3_1.pt",
    "./cache/wikitext2_3_128_987_1.pt",
]

for path in files:
    print("\n" + "=" * 70)
    print("FILE:", path)
    print("SIZE:", os.path.getsize(path) / 1024**2, "MB")

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    print("TYPE:", type(data))

    if isinstance(data, dict):
        print("KEYS:", list(data.keys())[:30])

        for key, value in list(data.items())[:10]:
            print(
                "KEY:", key,
                "TYPE:", type(value)
            )

            if torch.is_tensor(value):
                print(
                    "SHAPE:", tuple(value.shape),
                    "DTYPE:", value.dtype
                )

    elif torch.is_tensor(data):
        print("SHAPE:", tuple(data.shape))
        print("DTYPE:", data.dtype)

    elif isinstance(data, (list, tuple)):
        print("LENGTH:", len(data))

        if len(data) > 0:
            print("FIRST ITEM TYPE:", type(data[0]))
            if torch.is_tensor(data[0]):
                print("FIRST ITEM SHAPE:", data[0].shape)
