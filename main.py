"""
Main Pipeline Script
Author: ANGEL-MAVUYANGWA
Runs the complete end-to-end data workflow
"""

import subprocess
import sys
import os
import warnings
warnings.filterwarnings('ignore')

def create_directories():
    """Create project directories"""
    directories = ['data/raw', 'data/processed', 'reports', 'dashboard']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("Directories created successfully - main.py:18")

def run_script(script_name, step_description):
    """Run Python script safely"""
    print(f"\n{'='*60} - main.py:22")
    print(step_description)
    print(f"{'='*60} - main.py:24")
    
    if not os.path.exists(script_name):
        print(f"ERROR: File not found: {script_name} - main.py:27")
        return False
    
    try:
        result = subprocess.run([sys.executable, script_name], capture_output=True, text=True)
        print(result.stdout)
        
        if result.returncode != 0 and result.stderr:
            print(f"Warnings/Errors:\n{result.stderr} - main.py:35")
            return False
        
        return True
    except Exception as e:
        print(f"Error running {script_name}: {e} - main.py:40")
        return False

def main():
    print("""
    ============================================================
    STOCK PRICE PREDICTION - END-TO-END DATA PROJECT
    Author: ANGEL-MAVUYANGWA
    ============================================================
    
    PIPELINE STEPS:
    1. Data Collection
    2. Data Cleaning
    3. Data Analysis
    4. Visualization
    5. Prediction Models
    6. Dashboard Generation
    """)
    
    create_directories()
    
    steps = [
        ('src/data_cleaning.py', 'STEP 1 & 2: DATA COLLECTION AND CLEANING'),
        ('src/analysis.py', 'STEP 3: DATA ANALYSIS'),
        ('src/visualization.py', 'STEP 4: DATA VISUALIZATION'),
        ('src/prediction_model.py', 'STEP 5: MACHINE LEARNING MODELS')
    ]
    
    all_successful = True
    
    for script, description in steps:
        if not run_script(script, description):
            print(f"\nPipeline stopped at: {description}")
            all_successful = False
            break
    
    print(f"\n{'='*60}")
    print("PIPELINE EXECUTION SUMMARY")
    print(f"{'='*60}")
    
    if all_successful:
        print("\nALL STEPS COMPLETED SUCCESSFULLY!")
        print("\nGenerated Files:")
        
        generated_files = [
            'data/raw/raw_stock_data.csv',
            'data/processed/cleaned_stock_data.csv',
            'reports/insights_summary.csv',
            'reports/summary_statistics.csv',
            'reports/visualizations.png',
            'reports/correlation_matrix.png',
            'reports/feature_importance.csv',
            'reports/model_comparison.csv',
            'reports/future_predictions.csv'
        ]
        
        for file in generated_files:
            if os.path.exists(file):
                print(f"  [OK] {file}")
            else:
                print(f"  [MISSING] {file}")
        
        print(f"\n{'='*60}")
        print("STREAMLIT DASHBOARD")
        print(f"{'='*60}")
        print("\nRun this command to launch the dashboard:")
        print("\n  streamlit run dashboard/app.py\n")
        
        try:
            response = input("Launch dashboard now? (y/n): ")
            if response.lower() == 'y':
                subprocess.run(['streamlit', 'run', 'dashboard/app.py'])
        except:
            pass
    else:
        print("\nPIPELINE COMPLETED WITH ERRORS")
        print("\nPlease check the error messages above.")
        print("\nMake sure all dependencies are installed:")
        print("  pip install -r requirements.txt")

if __name__ == "__main__":
    main()