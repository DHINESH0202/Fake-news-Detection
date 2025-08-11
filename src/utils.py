import joblib
import os

def save_joblib(obj, filename):
    """
    Save an object to a file using joblib.
    
    Args:
        obj: Object to save (e.g., model, vectorizer)
        filename (str): File path where to save
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    joblib.dump(obj, filename)
    print(f"✅ Saved: {filename}")

def load_joblib(filename):
    """
    Load an object from a joblib file.
    
    Args:
        filename (str): File path to load
    Returns:
        Loaded object
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f"No such file: {filename}")
    obj = joblib.load(filename)
    print(f"✅ Loaded: {filename}")
    return obj

def print_separator(title=None):
    """
    Print a formatted separator to make console output cleaner.
    
    Args:
        title (str): Optional title to display between separators
    """
    print("\n" + "-" * 50)
    if title:
        print(f" {title} ".center(50, "-"))
        print("-" * 50 + "\n")
