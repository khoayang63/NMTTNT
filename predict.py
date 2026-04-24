import os
import runpy
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIR = os.path.join(ROOT_DIR, "source")
if SOURCE_DIR not in sys.path:
    sys.path.insert(0, SOURCE_DIR)

runpy.run_path(os.path.join(SOURCE_DIR, "predict.py"), run_name="__main__")
