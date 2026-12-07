/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.apache.beam.runners.dataflow.util;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.checkerframework.checker.nullness.qual.Nullable;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link AiAgents}. */
@RunWith(JUnit4.class)
public class AiAgentsTest {
  @Test
  public void testNoAgent() {
    assertEquals(Optional.empty(), AiAgents.detect(Map.of()));
    assertEquals(Optional.empty(), AiAgents.detect(Map.of("PATH", "/usr/bin")));
  }

  @Test
  public void testKnownVariableGivesFixedName() {
    assertEquals(Optional.of("claude_code"), AiAgents.detect(Map.of("CLAUDECODE", "1")));
    assertEquals(Optional.of("gemini_cli"), AiAgents.detect(Map.of("GEMINI_CLI", "1")));
    assertEquals(Optional.of("codex_cli"), AiAgents.detect(Map.of("CODEX_THREAD_ID", "abc")));
  }

  @Test
  public void testSwitchedOffVariableDoesNotCount() {
    for (String value : List.of("", "  ", "0", "false", "False", " FALSE ")) {
      assertEquals(value, Optional.empty(), AiAgents.detect(Map.of("CLAUDECODE", value)));
      assertEquals(value, Optional.empty(), AiAgents.detect(Map.of("AI_AGENT", value)));
    }
  }

  @Test
  public void testNullValueDoesNotCount() {
    Map<String, @Nullable String> env = new HashMap<>();
    env.put("CLAUDECODE", null);
    env.put("AI_AGENT", null);
    env.put("DO_NOT_TRACK", null);
    assertEquals(Optional.empty(), AiAgents.detect(env));
  }

  @Test
  public void testVariablesSeenOutsideAgentsDoNotCount() {
    assertEquals(
        Optional.empty(),
        AiAgents.detect(Map.of("COPILOT_GITHUB_TOKEN", "x", "REPL_ID", "x", "CODEX_CI", "1")));
  }

  @Test
  public void testVariableThatNeedsAValue() {
    assertEquals(Optional.empty(), AiAgents.detect(Map.of("CURSOR_EXTENSION_HOST_ROLE", "ui")));
    assertEquals(
        Optional.of("cursor"), AiAgents.detect(Map.of("CURSOR_EXTENSION_HOST_ROLE", "agent-exec")));
  }

  @Test
  public void testDeclaredKnownAgentWins() {
    assertEquals(
        Optional.of("gemini_cli"),
        AiAgents.detect(Map.of("AI_AGENT", "gemini_cli", "CLAUDECODE", "1")));
  }

  @Test
  public void testDeclaredAgentSpellings() {
    Map<String, String> spellings = new LinkedHashMap<>();
    spellings.put(" Claude-Code ", "claude_code");
    spellings.put("claude-code/2.1.0", "claude_code");
    spellings.put("opencode", "open_code");
    spellings.put("github-copilot-cli", "github_copilot");
    spellings.put("github_copilot", "github_copilot");
    spellings.put("Replit", "replit");
    spellings.forEach((value, name) ->
        assertEquals(value, Optional.of(name), AiAgents.detect(Map.of("AI_AGENT", value))));
  }

  @Test
  public void testDeclaredUnknownAgentIsNeverReportedAsWritten() {
    List<String> values = new ArrayList<>();
    values.add("my-agent/1.2");
    values.add("two words");
    values.add("alice@example.com");
    values.add("/home/alice/agent");
    values.add("x".repeat(300));
    values.add("a\r\nb: c");
    for (String value : values) {
      assertEquals(
          value, Optional.of(AiAgents.OTHER_AGENT), AiAgents.detect(Map.of("AI_AGENT", value)));
    }
  }

  @Test
  public void testDeclaredUnknownAgentYieldsToAKnownVariable() {
    assertEquals(
        Optional.of("claude_code"),
        AiAgents.detect(Map.of("AI_AGENT", "my-agent", "CLAUDECODE", "1")));
  }

  @Test
  public void testFirstListedVariableWins() {
    assertEquals(
        Optional.of("antigravity"),
        AiAgents.detect(Map.of("CLAUDECODE", "1", "ANTIGRAVITY_AGENT", "1")));
    assertEquals(
        Optional.of("gemini_cli"), AiAgents.detect(Map.of("CLAUDECODE", "0", "GEMINI_CLI", "1")));
  }

  @Test
  public void testOptOut() {
    for (String value : List.of("1", "true", " TRUE ")) {
      assertEquals(
          value,
          Optional.empty(),
          AiAgents.detect(Map.of("DO_NOT_TRACK", value, "CLAUDECODE", "1", "AI_AGENT", "cursor")));
    }
    for (String value : List.of("", "0", "false")) {
      assertEquals(
          value,
          Optional.of("claude_code"),
          AiAgents.detect(Map.of("DO_NOT_TRACK", value, "CLAUDECODE", "1")));
    }
  }

  @Test
  public void testJobUserAgentNamesAgent() {
    Map<String, String> sdk = new LinkedHashMap<>();
    sdk.put("name", "Apache Beam SDK for Java");
    sdk.put("version", "2.0.0");

    Map<String, Object> userAgent = AiAgents.jobUserAgent(sdk, false, Map.of("CLAUDECODE", "1"));

    assertEquals(
        List.of("name", "version", AiAgents.USER_AGENT_KEY), new ArrayList<>(userAgent.keySet()));
    assertEquals("Apache Beam SDK for Java", userAgent.get("name"));
    assertEquals("2.0.0", userAgent.get("version"));
    assertEquals("claude_code", userAgent.get(AiAgents.USER_AGENT_KEY));
  }

  @Test
  public void testJobUserAgentWithoutAgentIsTheSdkProperties() {
    Map<String, String> sdk = Map.of("name", "Apache Beam SDK for Java", "version", "2.0.0");

    assertEquals(sdk, AiAgents.jobUserAgent(sdk, false, Map.of()));
    assertEquals(
        sdk, AiAgents.jobUserAgent(sdk, false, Map.of("CLAUDECODE", "1", "DO_NOT_TRACK", "1")));
  }

  @Test
  public void testJobUserAgentOmitsAgentWhenBuildingATemplate() {
    Map<String, Object> userAgent =
        AiAgents.jobUserAgent(Map.of("name", "sdk"), true, Map.of("CLAUDECODE", "1"));

    assertFalse(userAgent.containsKey(AiAgents.USER_AGENT_KEY));
    assertEquals(Map.of("name", "sdk"), userAgent);
  }
}
