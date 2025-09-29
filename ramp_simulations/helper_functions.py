import json


def load_config_from_json(filepath):
    """
    Loads parameters from a JSON file into a Python dictionary.

    Args:
        filepath (str): Path to the JSON file.

    Returns:
        dict: Dictionary containing the loaded parameters.
    """
    try:
        with open(filepath, 'r') as f:
            config = json.load(f)
        return config
    except FileNotFoundError:
        print(f"Error: File '{filepath}' not found.")
        return {}
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON file: {e}")
        return {}



