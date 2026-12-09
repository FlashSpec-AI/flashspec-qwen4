# SPDX-License-Identifier: Apache-2.0
# Modified for the standalone FlashSpec Qwen4 package.
from .runtime import candidate_policy as certified
from .runtime import activation_emitter
emit = activation_emitter("Q35 HC")
