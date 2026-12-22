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

"""Stable domain exceptions for python_v2 DiT pipelines."""

from __future__ import annotations


class InvalidRequestError(ValueError):
    """Raised for deterministic request validation failures consistent across all ranks before collectives."""


class ResourceExhaustedError(ValueError):
    """Raised when a request exceeds an explicit memory or attention mask budget."""


class NumericalOverflowError(ArithmeticError):
    """Raised when denoising or VAE decoding produces non-finite values."""


__all__ = [
    "InvalidRequestError",
    "NumericalOverflowError",
    "ResourceExhaustedError",
]
