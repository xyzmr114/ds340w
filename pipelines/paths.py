"""Where the large data lives (Sentinel-2 cubes, weather files, caches).

Set the environment variable DS340W_DATA to the folder that holds the data, for example
    export DS340W_DATA=/path/to/ds340w_data
If it is not set, the scripts use <repo>/local_data, as before.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.abspath(os.environ.get("DS340W_DATA", os.path.join(ROOT, "local_data")))
