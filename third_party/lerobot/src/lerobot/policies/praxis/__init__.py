# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any

from .configuration_praxis import PraxisConfig
from .processor_praxis import make_praxis_pre_post_processors

__all__ = ["PraxisConfig", "PraxisPolicy", "make_praxis_pre_post_processors"]


# Keep optional model code out of configuration-only imports.
def __getattr__(name: str) -> Any:
    if name == "PraxisPolicy":
        from .modeling_praxis import PraxisPolicy

        return PraxisPolicy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
