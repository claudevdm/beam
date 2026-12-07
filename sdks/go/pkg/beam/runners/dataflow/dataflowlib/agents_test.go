// Licensed to the Apache Software Foundation (ASF) under one or more
// contributor license agreements.  See the NOTICE file distributed with
// this work for additional information regarding copyright ownership.
// The ASF licenses this file to You under the Apache License, Version 2.0
// (the "License"); you may not use this file except in compliance with
// the License.  You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package dataflowlib

import (
	"strings"
	"testing"
)

// fakeEnv returns a lookupEnv over the given variables.
func fakeEnv(env map[string]string) lookupEnv {
	return func(k string) (string, bool) {
		v, ok := env[k]
		return v, ok
	}
}

func TestDetectAIAgent(t *testing.T) {
	tests := []struct {
		name string
		env  map[string]string
		want string
	}{
		{"empty environment", map[string]string{}, ""},
		{"no agent", map[string]string{"PATH": "/usr/bin"}, ""},
		{"known variable gives fixed name", map[string]string{"CLAUDECODE": "1"}, "claude_code"},
		{"known variable with any value", map[string]string{"CODEX_THREAD_ID": "abc"}, "codex_cli"},
		{"empty variable", map[string]string{"CLAUDECODE": ""}, ""},
		{"blank variable", map[string]string{"CLAUDECODE": "  "}, ""},
		{"variable set to 0", map[string]string{"CLAUDECODE": "0"}, ""},
		{"variable set to false", map[string]string{"CLAUDECODE": " FALSE "}, ""},
		{"declared agent set to false", map[string]string{"AI_AGENT": "False"}, ""},
		{"variables seen outside agents", map[string]string{"COPILOT_GITHUB_TOKEN": "x", "REPL_ID": "x", "CODEX_CI": "1"}, ""},
		{"variable that needs a value, other value", map[string]string{"CURSOR_EXTENSION_HOST_ROLE": "ui"}, ""},
		{"variable that needs a value", map[string]string{"CURSOR_EXTENSION_HOST_ROLE": "agent-exec"}, "cursor"},
		{"declared known agent wins", map[string]string{"AI_AGENT": "gemini_cli", "CLAUDECODE": "1"}, "gemini_cli"},
		{"declared agent, other spelling", map[string]string{"AI_AGENT": " Claude-Code "}, "claude_code"},
		{"declared agent with version", map[string]string{"AI_AGENT": "claude-code/2.1.0"}, "claude_code"},
		{"declared agent alias", map[string]string{"AI_AGENT": "opencode"}, "open_code"},
		{"declared agent prefix", map[string]string{"AI_AGENT": "github-copilot-cli"}, "github_copilot"},
		{"declared agent without a variable of its own", map[string]string{"AI_AGENT": "Replit"}, "replit"},
		{"first listed variable wins", map[string]string{"CLAUDECODE": "1", "ANTIGRAVITY_AGENT": "1"}, "antigravity"},
		{"switched off variable yields to the next", map[string]string{"CLAUDECODE": "0", "GEMINI_CLI": "1"}, "gemini_cli"},
		{"declared unknown agent", map[string]string{"AI_AGENT": "my-agent/1.2"}, otherAgent},
		{"declared unknown agent, two words", map[string]string{"AI_AGENT": "two words"}, otherAgent},
		{"declared unknown agent, mail address", map[string]string{"AI_AGENT": "alice@example.com"}, otherAgent},
		{"declared unknown agent, path", map[string]string{"AI_AGENT": "/home/alice/agent"}, otherAgent},
		{"declared unknown agent, long", map[string]string{"AI_AGENT": strings.Repeat("x", 300)}, otherAgent},
		{"declared unknown agent, line break", map[string]string{"AI_AGENT": "a\r\nb: c"}, otherAgent},
		{"declared unknown agent yields to a known variable", map[string]string{"AI_AGENT": "my-agent", "CLAUDECODE": "1"}, "claude_code"},
		{"opt out", map[string]string{"DO_NOT_TRACK": " TRUE ", "CLAUDECODE": "1", "AI_AGENT": "cursor"}, ""},
		{"opt out with 1", map[string]string{"DO_NOT_TRACK": "1", "CLAUDECODE": "1"}, ""},
		{"opt out switched off", map[string]string{"DO_NOT_TRACK": "0", "CLAUDECODE": "1"}, "claude_code"},
		{"opt out empty", map[string]string{"DO_NOT_TRACK": "", "CLAUDECODE": "1"}, "claude_code"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if got := detectAIAgent(fakeEnv(test.env)); got != test.want {
				t.Errorf("detectAIAgent(%q) = %q, want %q", test.env, got, test.want)
			}
		})
	}
}

func TestDetectAIAgentEveryListedVariable(t *testing.T) {
	for _, c := range aiAgentChecks {
		value := c.requiredValue
		if value == "" {
			value = "1"
		}
		if got := detectAIAgent(fakeEnv(map[string]string{c.envVar: value})); got != c.name {
			t.Errorf("detectAIAgent(%s=%s) = %q, want %q", c.envVar, value, got, c.name)
		}
	}
}
