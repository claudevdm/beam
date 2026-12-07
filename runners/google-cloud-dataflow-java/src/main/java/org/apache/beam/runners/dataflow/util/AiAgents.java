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

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import org.checkerframework.checker.nullness.qual.Nullable;

/**
 * Tells the Dataflow service when an AI coding agent submitted the job.
 *
 * <p>The agent is recognized from environment variables that the agents set for the commands they
 * run. Only a name from a fixed list (or the word {@code other}) is ever reported: no value of an
 * environment variable, and nothing about the user, the machine or the pipeline. Setting {@code
 * DO_NOT_TRACK=1} turns this off.
 */
public final class AiAgents {
  /** Key of the agent's name in the job's {@code environment.userAgent}. */
  public static final String USER_AGENT_KEY = "agent.name";

  /** Reported when {@code AI_AGENT} names an agent that is not in the list below. */
  public static final String OTHER_AGENT = "other";

  private static final String DECLARED_AGENT_ENV = "AI_AGENT";
  private static final String OPT_OUT_ENV = "DO_NOT_TRACK";

  /** A check of one environment variable. */
  private static final class Check {
    final String variable;
    // Empty: any value matches.
    final String requiredValue;
    final String name;

    Check(String variable, String requiredValue, String name) {
      this.variable = variable;
      this.requiredValue = requiredValue;
      this.name = name;
    }
  }

  /**
   * The first match wins. Variables and names are taken from the Google Cloud CLI
   * (googlecloudsdk/core/util/agents.py), so that the same agent has the same name in both.
   * Variables that are also set outside of an agent session (access tokens, CI and hosting markers)
   * are left out on purpose, and unlike gcloud an empty, "0" or "false" value does not count.
   */
  private static final List<Check> CHECKS =
      List.of(
          new Check("ANTIGRAVITY_AGENT", "", "antigravity"),
          new Check("CLAUDECODE", "", "claude_code"),
          new Check("CLAUDE_CODE", "", "claude_code"),
          new Check("CLINE_ACTIVE", "", "cline"),
          new Check("CODEX_SANDBOX", "", "codex_cli"),
          new Check("CODEX_THREAD_ID", "", "codex_cli"),
          new Check("CURSOR_AGENT", "", "cursor"),
          new Check("CURSOR_TRACE_ID", "", "cursor"),
          new Check("CURSOR_EXTENSION_HOST_ROLE", "agent-exec", "cursor"),
          new Check("GEMINI_CLI", "", "gemini_cli"),
          new Check("OPENCODE", "", "open_code"),
          new Check("OPENCODE_CLIENT", "", "open_code"),
          new Check("ANDROID_STUDIO_AGENT", "", "android_studio_agent"),
          new Check("KIRO_AGENT_PATH", "", "kiro"),
          new Check("COPILOT_MODEL", "", "github_copilot"),
          new Check("COPILOT_ALLOW_ALL", "", "github_copilot"),
          new Check("AUGMENT_AGENT", "", "augment"));

  private AiAgents() {}

  /**
   * Returns the name of the AI coding agent running this process, if any.
   *
   * <p>The result is one of the names in this class or {@code other}; it is never text taken from
   * the environment.
   */
  public static Optional<String> detect(Map<String, ? extends @Nullable String> env) {
    if (optedOut(env)) {
      return Optional.empty();
    }
    String declared = declaredAgent(env);
    if (!declared.isEmpty() && !declared.equals(OTHER_AGENT)) {
      return Optional.of(declared);
    }
    for (Check check : CHECKS) {
      String value = value(env, check.variable);
      if (value.isEmpty()) {
        continue;
      }
      if (!check.requiredValue.isEmpty() && !check.requiredValue.equals(value)) {
        continue;
      }
      return Optional.of(check.name);
    }
    // AI_AGENT named an agent that is not in the list, or nothing was found.
    return declared.isEmpty() ? Optional.empty() : Optional.of(declared);
  }

  /**
   * Returns the {@code environment.userAgent} of a job: the properties of the SDK and, when an AI
   * coding agent submits the job, the agent's name.
   *
   * <p>A template is launched later by somebody else, so the agent that built it says nothing about
   * the jobs made from it.
   */
  public static Map<String, Object> jobUserAgent(
      Map<String, String> sdkProperties,
      boolean buildsTemplate,
      Map<String, ? extends @Nullable String> env) {
    Map<String, Object> userAgent = new LinkedHashMap<>(sdkProperties);
    if (!buildsTemplate) {
      detect(env).ifPresent(agent -> userAgent.put(USER_AGENT_KEY, agent));
    }
    return userAgent;
  }

  /** Returns the variable's value, or an empty string if it is unset or switched off. */
  private static String value(Map<String, ? extends @Nullable String> env, String variable) {
    @Nullable String value = env.get(variable);
    if (value == null) {
      return "";
    }
    value = value.strip();
    String lower = value.toLowerCase(Locale.ROOT);
    return lower.equals("0") || lower.equals("false") ? "" : value;
  }

  private static boolean optedOut(Map<String, ? extends @Nullable String> env) {
    @Nullable String value = env.get(OPT_OUT_ENV);
    if (value == null) {
      return false;
    }
    value = value.strip().toLowerCase(Locale.ROOT);
    return value.equals("1") || value.equals("true");
  }

  /** Returns the known name that AI_AGENT stands for, OTHER_AGENT, or an empty string. */
  private static String declaredAgent(Map<String, ? extends @Nullable String> env) {
    String value = value(env, DECLARED_AGENT_ENV);
    if (value.isEmpty()) {
      return "";
    }
    // "Claude-Code/2.1" and "claude_code" are the same agent.
    String name = value.toLowerCase(Locale.ROOT);
    int slash = name.indexOf('/');
    if (slash >= 0) {
      name = name.substring(0, slash);
    }
    name = name.strip().replace('-', '_');
    if (name.equals("opencode")) {
      return "open_code";
    }
    if (name.startsWith("github_copilot")) {
      return "github_copilot";
    }
    for (Check check : CHECKS) {
      if (check.name.equals(name)) {
        return check.name;
      }
    }
    // "replit" has no variable of its own in the list.
    if (name.equals("replit")) {
      return "replit";
    }
    return OTHER_AGENT;
  }
}
