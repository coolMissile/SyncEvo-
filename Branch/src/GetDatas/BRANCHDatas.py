import pickle
import os
import numpy as np
from pathlib import Path
from pyscipopt import Model

class BranchData():
    ########################################################
    ### Given number of instances and cities, obtain coordinates and distance matrix for each point in each instance ###
    ########################################################

    def __init__(self):
        pass
    def generate_instances(self, lp_path): #'./test'
        sample_files = [str(path) for path in Path(lp_path).glob("*.lp")]
        sample_files += [str(path) for path in Path(lp_path).glob("*.mps")]
        instance_data = sorted(sample_files)
        print("instance_data:", instance_data)
        return instance_data