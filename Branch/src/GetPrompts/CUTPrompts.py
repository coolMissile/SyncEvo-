class CutPrompts():
    #####################################################
    ### Prompt class, defining various prompts and their related returns ###
    #####################################################
    def __init__(self):
        # Task description prompt
        '''self.prompt_task = "Given a Mixed-Integer Linear Programming (MILP) problem during the cut selection process, \
your task is to design a Python function that intelligently scores all candidate cuts based on their parameters \
and the indices of already selected cuts. The goal is to accelerate MILP solving by selecting higher-quality cuts \
that enhance convergence and solver efficiency. Your scoring mechanism must explicitly exclude already selected cuts \
and evaluate each candidate in the context of the current selection, considering both individual potential \
(e.g., numerical strength, LP gap reduction, or diversification of violated constraints) and interactions with the selected set \
(e.g., penalizing redundancy or similar cuts from the same constraint family). You may introduce controlled randomness \
or diversity to avoid weak or repetitive cuts and to promote a complementary cut set. Overall, the objective is to generate \
a principled, context-aware, and flexible strategy for selecting cuts that leads to faster convergence and improved MILP performance."
'''
        
        '''self.prompt_task = "Given a Mixed-Integer Linear Programming (MILP) problem during the cut selection process, \
            your task is to design a Python function that intelligently scores all candidate cuts based on their parameters and the indices of already selected cuts.\
            The goal is to accelerate MILP solving by selecting higher-quality cuts that enhance convergence and solver efficiency. \
            Starting from the currently selected cuts, iteratively identify the most promising cuts to add, until the required number is reached. \
            The scoring mechanism should consider both the potential contribution of each cut (e.g., numerical strength, LP gap reduction, or diversification of violated constraints) and their mutual relationships, such as penalizing similar cuts from the same constraint family. \
            You may also introduce controlled randomness or diversity to avoid redundant or weak cuts and promote a more complementary cut set. \
            Overall, the objective is to generate a principled yet flexible strategy for selecting cuts that lead to faster convergence and improved MILP performance."
        '''
        
        self.prompt_task = "Given a Mixed-Integer Linear Programming (MILP) problem in the process of cut selection, including complete cut parameters, the current solver state, and the indices of already selected cuts.\
        We aim to accelerate the solving process through effective cut selection. \
        The task can be solved step-by-step: starting from the currently selected cuts, iteratively choose the most suitable cut to add to the sequence until the required number of cuts is reached. \
        In each step, you need to score all candidate cuts based on the information I provide, and I will select the high-scoring cuts to add into the model. \
        To avoid redundant or weak cuts, you may incorporate diversity or a degree of randomness in the selection process, while also considering the cuts that have already been selected.\
        You can also take into account correlations between cuts, for example, assigning similar scores to cuts derived from the same violated inequality family or constraint class, since they often have similar effects.This will help me build a more meaningful cut set.\
        Of course, I also welcome other interesting strategies that you might suggest."
        
        
        # Prompt function name: select next point
        self.prompt_func_name = "select_cut"
        # Prompt function inputs: current point, destination point, unvisited points, distance matrix
        self.prompt_func_inputs = ["num_cuts", "obj_parallelism", "efficacy", "support", "integral_support", "normalized_violation", "mean_coeff_cut", "max_coeff_cut", "min_coeff_cut", "std_coeff_cut", "mean_coeff_obj", "max_coeff_obj", "min_coeff_obj", "std_coeff_obj", "selected_cuts"]
        # Prompt function output: next point
        self.prompt_func_outputs = ["cut_score"]
        # Description of prompt function inputs and outputs
        self.prompt_inout_inf = "'num_cuts': Number of candidate cuts generated at the current node. 'num_cuts' is an integer.\
        'obj_parallelism': obj_parallelism[i] indicates the objective parallelism of the i-th candidate cut. 'obj_parallelism' is a Numpy array with length num_cuts. \
        'efficacy': efficacy[i] indicates the efficacy of the i-th candidate cut. 'efficacy' is a Numpy array with length num_cuts. \
        'support': support[i] indicates the proportion of variables involved in the i-th candidate cut. 'support' is a Numpy array with length num_cuts. \
        'integral_support': integral_support[i] indicates the proportion of integer variables in the i-th candidate cut. 'integral_support' is a Numpy array with length num_cuts. \
        'normalized_violation': normalized_violation[i] indicates the normalized violation of the i-th candidate cut under the current LP solution. 'normalized_violation' is a Numpy array with length num_cuts. \
        'mean_coeff_cut': mean_coeff_cut[i] indicates the mean of the coefficients of the i-th candidate cut. 'mean_coeff_cut' is a Numpy array with length num_cuts. \
        'max_coeff_cut': max_coeff_cut[i] indicates the maximum coefficient of the i-th candidate cut. 'max_coeff_cut' is a Numpy array with length num_cuts. \
        'min_coeff_cut': min_coeff_cut[i] indicates the minimum coefficient of the i-th candidate cut. 'min_coeff_cut' is a Numpy array with length num_cuts. \
        'std_coeff_cut': std_coeff_cut[i] indicates the standard deviation of the coefficients of the i-th candidate cut. 'std_coeff_cut' is a Numpy array with length num_cuts. \
        'mean_coeff_obj': mean_coeff_obj[i] indicates the mean of all objective coefficients, repeated for the i-th candidate cut. 'mean_coeff_obj' is a Numpy array with length num_cuts. \
        'max_coeff_obj': max_coeff_obj[i] indicates the maximum of all objective coefficients, repeated for the i-th candidate cut. 'max_coeff_obj' is a Numpy array with length num_cuts. \
        'min_coeff_obj': min_coeff_obj[i] indicates the minimum of all objective coefficients, repeated for the i-th candidate cut. 'min_coeff_obj' is a Numpy array with length num_cuts. \
        'std_coeff_obj': std_coeff_obj[i] indicates the standard deviation of all objective coefficients, repeated for the i-th candidate cut. 'std_coeff_obj' is a Numpy array with length num_cuts. \
        'selected_cuts': List of indices indicating cuts that have already been selected. This is a Python list of integers, length <= num_cuts. \
        'cut_score' is also a Numpy array that you need to create manually. The i-th element of the array corresponds to the i-th candidate cut."
        # Other prompt descriptions
        self.prompt_other_inf = "All are Numpy arrays. I don't give you 'cut_score' so that you need to create it manually. The length of the 'cut_score' array is also 'cut_num'."


    def get_task(self):
        #################################
        ### Get task description ###
        #################################
        return self.prompt_task
    
    def get_func_name(self):
        #################################
        ### Get prompt function name ###
        #################################
        return self.prompt_func_name
    
    def get_func_inputs(self):
        #################################
        ### Get prompt function inputs ###
        #################################
        return self.prompt_func_inputs
    
    def get_func_outputs(self):
        #################################
        ### Get prompt function outputs ###
        #################################
        return self.prompt_func_outputs
    
    def get_inout_inf(self):
        #################################
        ### Get prompt function input/output description ###
        #################################
        return self.prompt_inout_inf

    def get_other_inf(self):
        #################################
        ### Get other prompt descriptions ###
        #################################
        return self.prompt_other_inf