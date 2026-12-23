# Third-party notices

## Hugging Face transformers

`rms_norm_original` in `src/rmsnorm_oracle/torch_impl.py` is adapted from
`LlamaRMSNorm.forward` in Hugging Face transformers v5.27.1:

https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/llama/modeling_llama.py#L53-L67

Changes: the method is rewritten as a function of `(x, weight, eps)`, and the weight shape and
dtype are checked before the computation. The operation order is unchanged.

Notice from the source file:

```
Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.

This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
and OPT implementations in this library. It has been modified from its
original forms to accommodate minor architectural differences compared
to GPT-NeoX and OPT used by the Meta AI team that trained the model.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

The full text of the Apache License 2.0 is in `LICENSES/Apache-2.0.txt`.
