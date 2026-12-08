import json

def preview_json(path, num_items=3):
    
    try:
        with open(path) as file:
            data = json.load(file)

        if isinstance(data, list):
            preview_data = data[:num_items]
        elif isinstance(data, dict):
            preview_data = dict(list(data.items())[:num_items])
        else:
            ValueError("Unsupported Data Type.")
            return

        print(f"Preview of the first {num_items} items from {path}:")
        print(json.dumps(preview_data, indent=2))
        print(f"Total number of item : {len(data)}")

    except FileNotFoundError:
        print(f"File Not Found {path}")
    except json.JSONDecodeError:
        print(f"Invalid JSON in file: {path}")
    except Exception as e:
        print(f"An error occurred: {str(e)}")   

preview_json("./src/rag/data/docs.json")
    