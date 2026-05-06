import json
def myheurdiving_helper(mayrounddown, mayroundup, candsfrac, candsol, nlocksdown, nlocksup, obj, objnorm, pscostdown, pscostup, rootsolval, nNonz, isBinary):   
    try:
        # print("inside helper")
        path = "/root/cxy/LLM4AD-main/example/methods/reevo/diving/diving.py"
        with open(path, 'r') as file:
            contents = file.read()

        function_dict = {}
        exec(contents, function_dict)

        myheurdiving = function_dict['myheurdiving_helper']
        score, roundup = myheurdiving(mayrounddown, mayroundup, candsfrac, candsol, nlocksdown, nlocksup, obj, objnorm, pscostdown, pscostup, rootsolval, nNonz, isBinary)
        assert((type(score) == float) or (type(score) == int))
        assert( (type(roundup) == bool) or (type(roundup) == int) )
        return score, roundup
    except Exception as e:
        # set the state to decide whether the heur is executable or not, it is init in /home/yyzhou/LLM4Heur/LLMandEA/eval.py
        state = {
            "heur_executable": False,
            "error": str(e)
        }
        # import traceback
        # traceback.print_exc()
        with open('/root/cxy/LLM4AD-main/example/methods/reevo/diving/state.json', 'w') as f:
            json.dump(state, f, indent=4)
        return 0, 1