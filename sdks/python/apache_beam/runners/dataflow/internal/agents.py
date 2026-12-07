#
# Licensed to the Apache Software Foundation (ASF) under one or more
# contributor license agreements.  See the NOTICE file distributed with
# this work for additional information regarding copyright ownership.
# The ASF licenses this file to You under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with
# the License.  You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Tells the Dataflow service when an AI coding agent submitted the job.

The agent is recognized from environment variables that the agents set for the
commands they run. Only a name from a fixed list (or the word ``other``) is
ever reported: no value of an environment variable, and nothing about the
user, the machine or the pipeline. Setting ``DO_NOT_TRACK=1`` turns this off.

For internal use only; no backwards-compatibility guarantees.
"""

import os
from typing import Mapping
from typing import Optional

# Key of the agent's name in the job's ``environment.userAgent``.
AGENT_NAME_KEY = 'agent.name'

# Reported when AI_AGENT names an agent that is not in the list below.
OTHER_AGENT = 'other'

# (environment variable, value it must have or None for any, name to report).
# The first match wins. Variables and names are taken from the Google Cloud
# CLI (googlecloudsdk/core/util/agents.py) so that the same agent has the same
# name in both. Variables that are also set outside of an agent session
# (access tokens, CI and hosting markers) are left out on purpose, and unlike
# gcloud an empty, "0" or "false" value does not count.
_AI_AGENTS = (
    ('ANTIGRAVITY_AGENT', None, 'antigravity'),
    ('CLAUDECODE', None, 'claude_code'),
    ('CLAUDE_CODE', None, 'claude_code'),
    ('CLINE_ACTIVE', None, 'cline'),
    ('CODEX_SANDBOX', None, 'codex_cli'),
    ('CODEX_THREAD_ID', None, 'codex_cli'),
    ('CURSOR_AGENT', None, 'cursor'),
    ('CURSOR_TRACE_ID', None, 'cursor'),
    ('CURSOR_EXTENSION_HOST_ROLE', 'agent-exec', 'cursor'),
    ('GEMINI_CLI', None, 'gemini_cli'),
    ('OPENCODE', None, 'open_code'),
    ('OPENCODE_CLIENT', None, 'open_code'),
    ('ANDROID_STUDIO_AGENT', None, 'android_studio_agent'),
    ('KIRO_AGENT_PATH', None, 'kiro'),
    ('COPILOT_MODEL', None, 'github_copilot'),
    ('COPILOT_ALLOW_ALL', None, 'github_copilot'),
    ('AUGMENT_AGENT', None, 'augment'),
)

# Names that AI_AGENT may state. "replit" has no variable of its own above.
_KNOWN_NAMES = frozenset(name for _, _, name in _AI_AGENTS) | {'replit'}

# Other spellings of a known name that agents put in AI_AGENT.
_ALIASES = {'opencode': 'open_code'}


def _value(env: Mapping[str, str], variable: str) -> Optional[str]:
  """Returns the variable's value, or None if it is unset or switched off."""
  value = (env.get(variable) or '').strip()
  return None if value.lower() in ('', '0', 'false') else value


def _opted_out(env: Mapping[str, str]) -> bool:
  return (env.get('DO_NOT_TRACK') or '').strip().lower() in ('1', 'true')


def _declared_agent(env: Mapping[str, str]) -> Optional[str]:
  """Returns the known name that AI_AGENT stands for, or OTHER_AGENT."""
  value = _value(env, 'AI_AGENT')
  if value is None:
    return None
  # "Claude-Code/2.1" and "claude_code" are the same agent.
  name = value.lower().split('/')[0].strip().replace('-', '_')
  name = _ALIASES.get(name, name)
  if name.startswith('github_copilot'):
    return 'github_copilot'
  return name if name in _KNOWN_NAMES else OTHER_AGENT


def detect_ai_agent(env: Optional[Mapping[str, str]] = None) -> Optional[str]:
  """Returns the name of the AI coding agent running this process, if any.

  The result is one of the names in this module or ``other``; it is never
  text taken from the environment.
  """
  env = os.environ if env is None else env
  if _opted_out(env):
    return None
  declared = _declared_agent(env)
  if declared and declared != OTHER_AGENT:
    return declared
  for variable, required_value, name in _AI_AGENTS:
    value = _value(env, variable)
    if value is None:
      continue
    if required_value and value != required_value:
      continue
    return name
  # AI_AGENT named an agent that is not in the list, or nothing was found.
  return declared
