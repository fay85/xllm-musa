# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DP-local limits shared by MUSA graph capture and operator dispatch."""


def decode_request_limits(max_seqs: int, dp_size: int, max_tokens: int, width: int) -> tuple[int, int]:
    """Return the local request quota and the number of complete queries that fit."""
    if dp_size <= 0:
        raise ValueError("dp_size must be positive")
    quota = max_seqs // dp_size
    return quota, min(quota, max_tokens // width)
