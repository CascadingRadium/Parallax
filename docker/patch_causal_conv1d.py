"""Rewrite the GPU architectures causal-conv1d compiles for.

causal-conv1d's setup.py hardcodes a long list of -gencode flags (sm_75 ... sm_121) and ignores TORCH_CUDA_ARCH_LIST, so a
plain build compiles for all of them and takes a long time. This keeps only the architectures in $CAUSAL_CONV1D_ARCHS
(for example "80 89 90 120"). cubins run on later minor versions of the same major, so 80 also covers 86 and 87.

    CAUSAL_CONV1D_ARCHS="80 89" python patch_causal_conv1d.py path/to/setup.py
"""

import os
import re
import sys

path, archs = sys.argv[1], os.environ["CAUSAL_CONV1D_ARCHS"].split()
src = open(path).read()
block = re.compile(r'        cc_flag\.append\("-gencode"\)\n        cc_flag\.append\("arch=compute_75,code=sm_75"\)\n'
                   r'.*?arch=compute_121,code=sm_121"\)\n', re.S)
if len(block.findall(src)) != 1:
    sys.exit("causal-conv1d's setup.py no longer has the architecture block this patch expects; pin the version or update the patch")
new = "".join(f'        cc_flag += ["-gencode", "arch=compute_{a},code=sm_{a}"]\n' for a in archs)
open(path, "w").write(block.sub(lambda m: new, src, count=1))
print(f"causal-conv1d will be built for: {', '.join('sm_' + a for a in archs)}")
