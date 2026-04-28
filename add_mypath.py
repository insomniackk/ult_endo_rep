import sys
import os

def add_mypath():
    # Get the absolute path to the directory containing the current file
    this_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Assuming this file lives in the project root, i.e., `ult_endo_rep/`
    # So add this directory to sys.path
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)  # insert at front for priority
    
    # If you want to add particular subfolders explicitly, e.g., utils, models, neural_networks
    for subfolder in ['utils', 'models', 'neural_networks', 'losses', 'trainer']:
        subfolder_path = os.path.join(this_dir, subfolder)
        if os.path.isdir(subfolder_path) and subfolder_path not in sys.path:
            sys.path.insert(0, subfolder_path)  # insert at front

if __name__ == "__main__":
    add_mypath()
