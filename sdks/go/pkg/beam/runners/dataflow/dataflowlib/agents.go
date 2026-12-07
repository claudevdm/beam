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
)

// This file tells the Dataflow service when an AI coding agent submitted the
// job. The agent is recognized from environment variables that the agents set
// for the commands they run. Only a name from a fixed list (or the word
// "other") is ever reported: no value of an environment variable, and nothing
// about the user, the machine or the pipeline. Setting DO_NOT_TRACK=1 turns
// this off.

const (
	// declaredAgentEnv is where an agent may state its own name.
	declaredAgentEnv = "AI_AGENT"
	optOutEnv        = "DO_NOT_TRACK"
	// otherAgent is reported when AI_AGENT names an agent that is not in the
	// list below.
	otherAgent = "other"
)

// aiAgentCheck is a check of one environment variable.
type aiAgentCheck struct {
	envVar string
	// requiredValue, if set, is the only value that matches.
	requiredValue string
	// name is reported on a match.
	name string
}

// aiAgentChecks are tried in order; the first match wins. Variables and names
// are taken from the Google Cloud CLI (googlecloudsdk/core/util/agents.py), so
// that the same agent has the same name in both. Variables that are also set
// outside of an agent session (access tokens, CI and hosting markers) are left
// out on purpose, and unlike gcloud an empty, "0" or "false" value does not
// count.
var aiAgentChecks = []aiAgentCheck{
	{"ANTIGRAVITY_AGENT", "", "antigravity"},
	{"CLAUDECODE", "", "claude_code"},
	{"CLAUDE_CODE", "", "claude_code"},
	{"CLINE_ACTIVE", "", "cline"},
	{"CODEX_SANDBOX", "", "codex_cli"},
	{"CODEX_THREAD_ID", "", "codex_cli"},
	{"CURSOR_AGENT", "", "cursor"},
	{"CURSOR_TRACE_ID", "", "cursor"},
	{"CURSOR_EXTENSION_HOST_ROLE", "agent-exec", "cursor"},
	{"GEMINI_CLI", "", "gemini_cli"},
	{"OPENCODE", "", "open_code"},
	{"OPENCODE_CLIENT", "", "open_code"},
	{"ANDROID_STUDIO_AGENT", "", "android_studio_agent"},
	{"KIRO_AGENT_PATH", "", "kiro"},
	{"COPILOT_MODEL", "", "github_copilot"},
	{"COPILOT_ALLOW_ALL", "", "github_copilot"},
	{"AUGMENT_AGENT", "", "augment"},
}

// lookupEnv has the signature of os.LookupEnv.
type lookupEnv func(string) (string, bool)

// envValue returns the variable's value, or "" if it is unset or switched off.
func envValue(lookup lookupEnv, envVar string) string {
	v, _ := lookup(envVar)
	v = strings.TrimSpace(v)
	if l := strings.ToLower(v); l == "0" || l == "false" {
		return ""
	}
	return v
}

func optedOut(lookup lookupEnv) bool {
	v, _ := lookup(optOutEnv)
	v = strings.ToLower(strings.TrimSpace(v))
	return v == "1" || v == "true"
}

// declaredAgent returns the known name that AI_AGENT stands for, otherAgent
// if it names an agent that is not in the list, or "" if it is not set.
func declaredAgent(lookup lookupEnv) string {
	v := envValue(lookup, declaredAgentEnv)
	if v == "" {
		return ""
	}
	// "Claude-Code/2.1" and "claude_code" are the same agent.
	name, _, _ := strings.Cut(strings.ToLower(v), "/")
	name = strings.ReplaceAll(strings.TrimSpace(name), "-", "_")
	if name == "opencode" {
		return "open_code"
	}
	if strings.HasPrefix(name, "github_copilot") {
		return "github_copilot"
	}
	for _, c := range aiAgentChecks {
		if c.name == name {
			return c.name
		}
	}
	// "replit" has no variable of its own in the list.
	if name == "replit" {
		return "replit"
	}
	return otherAgent
}

// detectAIAgent returns the name of the AI coding agent running this process,
// or "" if there is none. The result is one of the names in this file or
// "other"; it is never text taken from the environment.
func detectAIAgent(lookup lookupEnv) string {
	if optedOut(lookup) {
		return ""
	}
	declared := declaredAgent(lookup)
	if declared != "" && declared != otherAgent {
		return declared
	}
	for _, c := range aiAgentChecks {
		v := envValue(lookup, c.envVar)
		if v == "" {
			continue
		}
		if c.requiredValue != "" && v != c.requiredValue {
			continue
		}
		return c.name
	}
	// AI_AGENT named an agent that is not in the list, or nothing was found.
	return declared
}
