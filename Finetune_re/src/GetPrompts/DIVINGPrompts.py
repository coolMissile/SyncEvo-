class CutPrompts():
    #####################################################
    ### Prompt class, defining various prompts and their related returns ###
    #####################################################
    def __init__(self):
        # Task description prompt
        self.prompt_task = "You are designing a diving heuristic scoring function for Mixed Integer Linear Programming (MILP) problems within the SCIP optimization framework. \
This function is critical for guiding the search process during the diving heuristic phase. \
In MILP solving, diving heuristics explore a single path down the search tree by fixing variables step by step. \
Your function evaluates candidate variables to determine which one should be fixed next and in which direction (up or down). \
This is part of the SCIP solver's core heuristics, so performance and correctness are crucial. \
The function receives 13 features describing each candidate variable's state in the current LP relaxation, including feasibility flags, solution values, constraint interactions, objective information, historical pseudocosts, and structural properties. \
You must return a tuple (score, roundup), where score is a float value and higher score means this variable is more preferred for diving, and roundup is a boolean or integer indicating whether to round up or down. \
You must strictly satisfy the following constraints: if mayrounddown is False, you cannot round down; if mayroundup is False, you cannot round up; for binary variables, you should generally prefer the rounding direction that better preserves feasibility; and the score should reflect both the potential for finding feasible solutions and improving the objective. \
Your design should consider variable fixings that are likely to maintain feasibility, prefer variables with strong pseudocost signals, account for constraint locking to avoid infeasible paths, balance objective improvement with feasibility preservation, and exploit fractional structure such that values close to 0 often favor rounding down while values close to 1 often favor rounding up. \
Overall, your goal is to implement a sophisticated, efficient, robust, and solver-friendly heuristic scoring rule that can work well across diverse MILP problem types and outperform simple fractionality-based strategies."

        # Prompt function name
        self.prompt_func_name = "myheurdiving_helper"

        # Prompt function inputs
        self.prompt_func_inputs = [
            "mayrounddown", "mayroundup", "candsfrac", "candsol", "nlocksdown", "nlocksup",
            "obj", "objnorm", "pscostdown", "pscostup", "rootsolval", "nNonz", "isBinary"
        ]

        # Prompt function output
        self.prompt_func_outputs = ["score", "roundup"]

        # Description of prompt function inputs and outputs
        self.prompt_inout_inf = "'mayrounddown': Whether the candidate variable can be rounded down. 'mayrounddown' is a bool. \
'mayroundup': Whether the candidate variable can be rounded up. 'mayroundup' is a bool. \
'candsfrac': Fractional part of the candidate variable's LP solution value. 'candsfrac' is a float, typically between 0 and 1. \
'candsol': LP solution value of the candidate variable. 'candsol' is a float. \
'nlocksdown': Number of constraints locking the variable in the downward direction. 'nlocksdown' is an integer. \
'nlocksup': Number of constraints locking the variable in the upward direction. 'nlocksup' is an integer. \
'obj': Objective coefficient of the candidate variable. 'obj' is a float. \
'objnorm': Norm of the objective vector. 'objnorm' is a float. \
'pscostdown': Pseudocost associated with rounding the variable down. 'pscostdown' is a float. \
'pscostup': Pseudocost associated with rounding the variable up. 'pscostup' is a float. \
'rootsolval': Solution value of the candidate variable at the root node. 'rootsolval' is a float. \
'nNonz': Number of non-zero entries in the variable column. 'nNonz' is an integer. \
'isBinary': Whether the candidate variable is binary. 'isBinary' is a bool. \
'score': A float returned by the function. Higher score means the variable is more preferred for diving. \
'roundup': A boolean or integer returned by the function. True or 1 means round up; False or 0 means round down."

        # Other prompt descriptions
        self.prompt_other_inf = "The returned result must be a tuple '(score, roundup)'. \
The implementation must respect rounding feasibility: if 'mayrounddown' is False, the function must not choose rounding down(must set roundup=True if feasible); if 'mayroundup' is False, the function must not choose rounding up(must set roundup=False if feasible). \
The heuristic should combine feasibility preservation, pseudocost guidance, lock information, objective-related signals, and structural information to produce a robust diving decision."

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