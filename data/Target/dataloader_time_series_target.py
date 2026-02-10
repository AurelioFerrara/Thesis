import pandas as pd
from pyaxis import pyaxis
import os

def load_px_data(file_path):
    """
    Loads the full .px file into a structured DataFrame.
    No filtering is applied, providing the full raw 'cube'.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Could not find file at: {file_path}")

    print(f"Loading: {file_path}...")
    
    px = pyaxis.parse(file_path, encoding='iso-8859-15')
    
    df = px['DATA']
    
    df['DATA'] = pd.to_numeric(df['DATA'], errors='coerce')
    
    return df

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    FILE_NAME = "px-x-0603020000_101.px"
    FILE_PATH = os.path.join(script_dir, FILE_NAME)
    
    try:
        raw_data = load_px_data(FILE_PATH)
        
        print("\n--- Raw Data Successfully Loaded ---")
        print(f"Total entries: {len(raw_data)}")
        print("\nColumns available for your next preprocessing step:")
        print(raw_data.columns.tolist())
        
        output_path = os.path.join(script_dir, "target_data_raw.csv")
        raw_data.to_csv(output_path, index=False)
        print(f"\nSuccess: Raw data saved to {output_path}")
        
    except Exception as e:
        print(f"\nCRITICAL ERROR: {e}")  