import json
import os

def main():
    json_path = "./preprocessed_pm/train_test_split.json"
    dataset_path = "./preprocessed_pm/"
    output_path = "./larm.json"
    with open(json_path, "r") as f:
        data = json.load(f)
    sample_ids = os.listdir(dataset_path)
    train_paths = []
    test_paths = []
    for category, train_test in data.items():
        train_list = train_test["train"]
        for train_id in train_list:
            train_paths.append(os.path.abspath(os.path.join(dataset_path, train_id)))
        test_list = train_test["test"]
        for test_id in test_list:
            test_paths.append(os.path.abspath(os.path.join(dataset_path, test_id)))
    result_json = {
        "train": train_paths,
        "test": test_paths
    }
    with open(output_path, "w") as f:
        json.dump(result_json, f, indent = 4)

if __name__ == "__main__":
    main()