import sys
from transformers import AutoModelForCausalLM, PreTrainedTokenizerBase

_orig_fp = AutoModelForCausalLM.from_pretrained.__func__

@classmethod
def _patched_fp(cls, *args, **kwargs):
    kwargs.setdefault("use_kernels", False)
    return _orig_fp(cls, *args, **kwargs)

AutoModelForCausalLM.from_pretrained = _patched_fp

# Default enable_thinking=False for chat-template evals so concise answers fit inside max_gen_toks
_orig_act = PreTrainedTokenizerBase.apply_chat_template

def _patched_act(self, *args, **kwargs):
    kwargs.setdefault("enable_thinking", False)
    return _orig_act(self, *args, **kwargs)

PreTrainedTokenizerBase.apply_chat_template = _patched_act

import lm_eval.__main__ as lm_main

sys.argv = ["lm_eval"] + sys.argv[1:]
lm_main.cli_evaluate()
