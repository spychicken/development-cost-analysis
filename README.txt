Kyle Espinosa
Professor Junho Chun
ARC 500 - Programming with Python
December 11, 2026

--------------------------------------------------------------------------------------------------
PROJECT PROGRAM CONTEXT:

 - The following program was built for to automate testing different housing developmental 
   scenarios for another class titled "ARC 500 - Housing Futures" taught by Professor Lori Brown.
 - The program includes files that makes the program runnable from any device. The following files 
   included are:
	START_MAC.command
	START_WINDOWS.bat

--------------------------------------------------------------------------------------------------
AI ACKNOWLEDGEMENTS:

The following program uses AI to write the program for the following project. To be completely 
transparent, the ZIP folder includes "AI_log.txt" that shows prompts that we're used along with 
responses provided by the AI. There are also files that we're created by AI, while others that 
we're made by myself. To make that distinction, they will be listed below:

AI Files:
 - housing_dashboard.py
 - START_MAC.command
 - START_WINDOWS.bat
 - requirements.txt
 - .agents        (created from the Python file made by AI)
 - .streamlit     (created from the Python file made by AI)
 - .venv          (created from the Python file made by AI)

HANDMADE Files:
 - baseline_energy_consumption.csv
 - city_locations.csv
 - environmental_strategies.csv
 - insurance_cost.csv
 - maintenance_cost.csv
 - management_cost.csv
 - property_tax.csv
 - regional_construction_costs.csv
 - soft_costs.csv
 - AI_log.txt
 - ARC 500 - Programming with Python - Final Presentation.pptx
 - ARC 500 - Project 2 - Sources.pdf
 - A1_board.pdf
 - Sketches       (Hand drawn sketches during planning stage)

------------------------------------------------------------------------------------------------
HOW TO RUN PYTHON PROGRAM:

There are multiple ways to run the following program. I will list two ways incase one of the two 
fail. The first one is written by me, and the second one by AI.

---------- Personal Suggested ----------

To run the following program, you must follow these instructions:
 1. Extract the ZIP folder. (Make sure to keep housing_dashboard.py and ALL CSV files together0
 2. Right click "START_MAC.command" or "START_WINDOWS.bat" depending on your device.
 3. In the pop up, press "Run as administrator"

The program should automatically open a new window in your browser. The program should run while 
the terminal is open.

---------- AI Suggested ----------

1. Extract the ZIP folder. Keep housing_dashboard.py and the nine CSVs together.
2. Open a terminal (Windows: open the folder in File Explorer, type cmd in the address bar, and 
   press Enter). Use your normal Python environment.
3. Install once:
       python -m pip install -r requirements.txt
4. Run:
       python -m streamlit run housing_dashboard.py
   Open the local URL printed in your terminal if the browser does not open.
   Stop the local server using Ctrl+C. If Windows uses py instead of python,
   substitute py in both commands. Do not run the file directly with Spyder's
   Run button: Streamlit uses its own command-line launcher.

All filenames are the original unnumbered names. The CSVs are the latest uploads, copied without 
changing their data. No API key or web access is needed for the calculations once Python 
dependencies are installed.
