class BranchPrompts():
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
        
        self.prompt_task = "Given a Mixed-Integer Linear Programming (MILP) problem at the root node branching stage, including complete variable features, constraint features, and edge features from the bipartite graph representation.\
We aim to accelerate the solving process through effective variable selection for branching.\
The task requires scoring all candidate variables based on the comprehensive feature information I provide, and I will select the highest-scoring variable to branch on.\
To make balanced branching decisions, you should consider various aspects including variable types, LP solution characteristics, basis status, and constraint interactions.\
You may also incorporate considerations of variable correlations and diversity in the scoring process, while focusing on variables that are most likely to improve the dual bound.\
The scoring should reflect the variable's potential to reduce the search tree size and accelerate convergence to the optimal solution.\
I welcome intelligent scoring strategies that combine both traditional branching rules and learned patterns from historical solving data."
        
        
        # Prompt function name: select next point
        self.prompt_func_name = "select_variable"
        # Prompt function inputs: current point, destination point, unvisited points, distance matrix
        # self.prompt_func_inputs = ["num_vars", "num_cons", "num_edges", "var_type", "coef_normalized", "has_lb", "has_ub", "sol_is_at_lb", "sol_is_at_ub", "sol_frac", "basis_status", "reduced_cost", "age", "sol_val", "inc_val", "avg_inc_val", "obj_cosine_similarity", "bias", "is_tight", "cons_age", "dualsol_val_normalized", "edge_coef_normalized"]
        self.prompt_func_inputs = ["num_vars", "num_cons", "num_edges",               "coef_normalized", "has_lb", "has_ub", "sol_is_at_lb", "sol_is_at_ub", "sol_frac",                 "reduced_cost", "age", "sol_val", "inc_val", "avg_inc_val", "obj_cosine_similarity", "bias", "is_tight", "cons_age", "dualsol_val_normalized", "edge_coef_normalized"]
        # Prompt function output: next point
        self.prompt_func_outputs = ["variable_score"]
        # Description of prompt function inputs and outputs
        self.prompt_inout_inf = "'num_vars': Number of variables in the MILP problem. 'num_vars' is an integer.\
        'num_cons': Number of constraints in the MILP problem. 'num_cons' is an integer.\
        'num_edges': Number of non-zero coefficients in the constraint matrix. 'num_edges' is an integer.\
        'coef_normalized': coef_normalized[i] indicates the normalized objective coefficient of the i-th variable. 'coef_normalized' is a Numpy array with length num_vars. Each element is a float value.\
        'has_lb': has_lb[i] indicates whether the i-th variable has a lower bound. 'has_lb' is a Numpy array with length num_vars. Each element is 1 (True) or 0 (False).\
        'has_ub': has_ub[i] indicates whether the i-th variable has an upper bound. 'has_ub' is a Numpy array with length num_vars. Each element is 1 (True) or 0 (False).\
        'sol_is_at_lb': sol_is_at_lb[i] indicates whether the LP solution of the i-th variable is at its lower bound. 'sol_is_at_lb' is a Numpy array with length num_vars. Each element is 1 (True) or 0 (False).\
        'sol_is_at_ub': sol_is_at_ub[i] indicates whether the LP solution of the i-th variable is at its upper bound. 'sol_is_at_ub' is a Numpy array with length num_vars. Each element is 1 (True) or 0 (False).\
        'sol_frac': sol_frac[i] indicates the fractionality of the LP solution for the i-th variable. 'sol_frac' is a Numpy array with length num_vars. Each element is a float between 0 and 0.5.\
        'reduced_cost': reduced_cost[i] indicates the normalized reduced cost of the i-th variable. 'reduced_cost' is a Numpy array with length num_vars. Each element is a float value.\
        'age': age[i] indicates the normalized age of the i-th variable. 'age' is a Numpy array with length num_vars. Each element is a float between 0 and 1.\
        'sol_val': sol_val[i] indicates the LP solution value of the i-th variable. 'sol_val' is a Numpy array with length num_vars. Each element is a float value.\
        'inc_val': inc_val[i] indicates the incumbent solution value of the i-th variable. 'inc_val' is a Numpy array with length num_vars. Each element is a float value or NaN if no incumbent exists.\
        'avg_inc_val': avg_inc_val[i] indicates the average incumbent solution value of the i-th variable. 'avg_inc_val' is a Numpy array with length num_vars. Each element is a float value or NaN if no incumbent exists.\
        'obj_cosine_similarity': obj_cosine_similarity[i] indicates the objective cosine similarity of the i-th constraint. 'obj_cosine_similarity' is a Numpy array with length num_cons. Each element is a float between -1 and 1.\
        'bias': bias[i] indicates the normalized bias term of the i-th constraint. 'bias' is a Numpy array with length num_cons. Each element is a float value.\
        'is_tight': is_tight[i] indicates whether the i-th constraint is tight at the current LP solution. 'is_tight' is a Numpy array with length num_cons. Each element is 1 (True) or 0 (False).\
        'cons_age': cons_age[i] indicates the normalized age of the i-th constraint. 'cons_age' is a Numpy array with length num_cons. Each element is a float between 0 and 1.\
        'dualsol_val_normalized': dualsol_val_normalized[i] indicates the normalized dual solution value of the i-th constraint. 'dualsol_val_normalized' is a Numpy array with length num_cons. Each element is a float value.\
        'edge_coef_normalized': edge_coef_normalized[i] indicates the normalized coefficient value of the i-th edge in the constraint matrix. 'edge_coef_normalized' is a Numpy array with length num_edges. Each element is a float value.\
        'variable_score' is also a Numpy array that you need to create manually. The i-th element of the array corresponds to the i-th variable."
        # Other prompt descriptions
        
        self.prompt_other_inf = "All are Numpy arrays. I don't give you 'variable_score' so that you need to create it manually. The length of the 'variable_score' array is 'num_vars'."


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