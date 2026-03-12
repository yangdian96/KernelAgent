# Copyright (c) Meta Platforms, Inc. and affiliates.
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

"""Custom OpenAI-compatible provider for third-party API endpoints."""

import os

from .openai_base import OpenAICompatibleProvider


class CustomOpenAIProvider(OpenAICompatibleProvider):
    """Provider for OpenAI-compatible third-party API endpoints.

    Configure via environment variables:
      CUSTOM_OPENAI_BASE_URL - API base URL (e.g. http://example.com/v1)
      CUSTOM_OPENAI_API_KEY  - API key for the custom endpoint
    """

    def __init__(self):
        base_url = os.environ.get("CUSTOM_OPENAI_BASE_URL")
        super().__init__(api_key_env="CUSTOM_OPENAI_API_KEY", base_url=base_url)

    @property
    def name(self) -> str:
        return "custom_openai"

    def get_max_tokens_limit(self, model_name: str) -> int:
        return int(os.environ.get("CUSTOM_OPENAI_MAX_TOKENS", "8192"))
