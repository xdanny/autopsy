import { useEffect, useRef, useState } from "react";
import {
  api,
  type AgentModelOption,
  type AgentStatusResponse,
} from "../api";
import type { ChartSpec, PinnedChart } from "../types";
import { MarkdownView } from "./MarkdownView";
import { MosaicChart } from "./MosaicChart";

export interface DraftChart {
  id: string;
  slug?: string;
  title: string;
  description?: string;
  sql?: string;
  mosaic_spec: Record<string, unknown>;
}

export interface SqlProgressEvent {
  query_id: string;
  status: "running" | "streaming" | "done" | "error";
  sql: string;
  rows_done: number;
  total_rows: number;
  elapsed_s: number;
  model?: string;
  error?: string;
  sample_rows?: Array<Record<string, unknown>>;
}

interface ToolCall {
  name: string;
  callId?: string;
  sql?: string;
}

interface ChatMsg {
  id: string;
  role: "user" | "assistant";
  text: string;
  harnessLabel?: string;
  tools?: ToolCall[];
  status?: string;
  streaming?: boolean;
}

const MIME_DRAFT_CHART = "application/x-autopsy-draft-chart";
const MIME_SAVED_SLUG = "application/x-autopsy-saved-slug";

function modelKey(m: AgentModelOption): string {
  return JSON.stringify([m.provider ?? "", m.id]);
}

function modelMatchesConfigured(m: AgentModelOption, configured: string): boolean {
  if (!configured) return false;
  if (m.id === configured || m.label === configured) return true;
  if (m.provider && `${m.provider}/${m.id}` === configured) return true;
  return false;
}

export function DashboardView({
  dataset,
  currentUrl,
  draftCharts,
  onDismissDraft,
  onPreviewChart,
  sqlProgress,
  onDismissSqlProgress,
}: {
  dataset: string;
  currentUrl: string;
  draftCharts: DraftChart[];
  onDismissDraft: (id: string) => void;
  onPreviewChart?: (chart: Omit<DraftChart, "id">) => void;
  sqlProgress?: SqlProgressEvent | null;
  onDismissSqlProgress?: () => void;
}) {
  const [savedCharts, setSavedCharts] = useState<PinnedChart[]>([]);
  const [defaultCharts, setDefaultCharts] = useState<Record<string, ChartSpec>>({});
  const [dropActive, setDropActive] = useState(false);

  // Pluggable local agent harness streaming chat state
  const [agentStatus, setAgentStatus] = useState<AgentStatusResponse | null>(null);
  const [selectedHarness, setSelectedHarness] = useState<string>("");
  const [modelCatalog, setModelCatalog] = useState<{
    harness: string;
    models: AgentModelOption[];
    error: string | null;
  }>({ harness: "", models: [], error: null });
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [loadingModels, setLoadingModels] = useState(false);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [sessionResumable, setSessionResumable] = useState(true);
  const [messages, setMessages] = useState<ChatMsg[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [liveElapsed, setLiveElapsed] = useState(0);

  const abortRef = useRef<AbortController | null>(null);
  const epochRef = useRef(0);
  const datasetEpochRef = useRef(0);
  const feedEndRef = useRef<HTMLDivElement | null>(null);
  const sqlStartRef = useRef<{ qid: string; startedAt: number } | null>(null);
  const [showSql, setShowSql] = useState(false);
  const lastSqlEventRef = useRef(Date.now());
  const [sqlSilentFor, setSqlSilentFor] = useState(0);
  const sqlRunning = sqlProgress?.status === "running" || sqlProgress?.status === "streaming";
  const sqlStalled = sqlRunning && sqlSilentFor > 30;

  useEffect(() => {
    lastSqlEventRef.current = Date.now();
    setSqlSilentFor(0);
  }, [sqlProgress]);

  useEffect(() => {
    if (!sqlRunning) return;
    const id = window.setInterval(() => setSqlSilentFor((Date.now() - lastSqlEventRef.current) / 1000), 1000);
    return () => window.clearInterval(id);
  }, [sqlRunning]);

  useEffect(() => {
    if (!sqlProgress || (sqlProgress.status !== "running" && sqlProgress.status !== "streaming")) {
      sqlStartRef.current = null;
      return;
    }
    if (!sqlStartRef.current || sqlStartRef.current.qid !== sqlProgress.query_id) {
      sqlStartRef.current = {
        qid: sqlProgress.query_id,
        startedAt: Date.now() - Math.round((sqlProgress.elapsed_s || 0) * 1000),
      };
    }
    const tick = () => {
      if (!sqlStartRef.current) return;
      setLiveElapsed(Math.max(0, (Date.now() - sqlStartRef.current.startedAt) / 1000));
    };
    tick();
    const id = window.setInterval(tick, 250);
    return () => window.clearInterval(id);
  }, [sqlProgress?.query_id, sqlProgress?.status]);

  const load = async (expectedEpoch?: number) => {
    const reqEpoch = expectedEpoch ?? datasetEpochRef.current;
    const [p, c] = await Promise.all([api.listPinnedCharts(dataset), api.getCharts(dataset)]);
    if (datasetEpochRef.current !== reqEpoch) return;
    setSavedCharts(p.pinned_charts);
    setDefaultCharts(c.charts);
  };

  const resetConversation = () => {
    epochRef.current += 1;
    abortRef.current?.abort();
    abortRef.current = null;
    setSending(false);
    setSessionId(null);
    setSessionResumable(true);
    setMessages([]);
    onDismissSqlProgress?.();
  };

  useEffect(() => {
    datasetEpochRef.current += 1;
    const reqEpoch = datasetEpochRef.current;
    resetConversation();
    void load(reqEpoch);
    return () => {
      epochRef.current += 1;
      abortRef.current?.abort();
      abortRef.current = null;
    };
  }, [dataset]);

  useEffect(() => {
    let cancelled = false;
    void api
      .agentStatus()
      .then((st) => {
        if (cancelled) return;
        setAgentStatus(st);
        const initialHarness =
          st.active_harness ||
          st.harnesses.find((h) => h.available)?.id ||
          st.harnesses[0]?.id ||
          "";
        setSelectedHarness((prev) => prev || initialHarness);
        const configuredOwnedByInitial =
          Boolean(st.active_harness) &&
          st.active_harness === initialHarness &&
          (st.default_harness === "auto" || st.default_harness === st.active_harness);
        if (st.agent_model && configuredOwnedByInitial) {
          setSelectedModel((prev) => prev || st.agent_model || "");
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const currentHarness =
    agentStatus?.harnesses.find((h) => h.id === selectedHarness) ??
    agentStatus?.harnesses.find((h) => h.id === agentStatus.active_harness) ??
    agentStatus?.harnesses[0] ??
    null;

  useEffect(() => {
    if (!selectedHarness || !currentHarness?.available || !currentHarness.capabilities.model_selection) {
      setModelCatalog({ harness: selectedHarness, models: [], error: null });
      setLoadingModels(false);
      return;
    }
    let cancelled = false;
    setModelCatalog({ harness: selectedHarness, models: [], error: null });
    setLoadingModels(true);
    void api
      .agentModels(selectedHarness)
      .then((res) => {
        if (cancelled) return;
        const models = res.models ?? [];
        setModelCatalog({ harness: selectedHarness, models, error: res.error ?? null });
        setSelectedModel((prev) => {
          if (!prev) return prev;
          const match = models.find((m) => modelKey(m) === prev || modelMatchesConfigured(m, prev));
          return match ? modelKey(match) : prev;
        });
      })
      .catch((err) => {
        if (!cancelled) {
          setModelCatalog({
            harness: selectedHarness,
            models: [],
            error: err instanceof Error ? err.message : String(err),
          });
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingModels(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedHarness, currentHarness?.available, currentHarness?.capabilities.model_selection]);

  const availableModels = modelCatalog.harness === selectedHarness ? modelCatalog.models : [];
  const modelsError = modelCatalog.harness === selectedHarness ? modelCatalog.error : null;

  useEffect(() => {
    feedEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, draftCharts.length, sqlProgress?.rows_done, sqlProgress?.status]);

  const handleHarnessChange = (nextHarness: string) => {
    if (nextHarness === selectedHarness) return;
    resetConversation();
    setSelectedHarness(nextHarness);
    setSelectedModel("");
  };

  const handleModelChange = (nextModel: string) => {
    if (nextModel === selectedModel) return;
    resetConversation();
    setSelectedModel(nextModel);
  };

  const stopGeneration = () => {
    epochRef.current += 1;
    abortRef.current?.abort();
    abortRef.current = null;
    setSending(false);
    onDismissSqlProgress?.();
    setMessages((prev) =>
      prev.map((m) => (m.streaming ? { ...m, streaming: false, text: m.text || "(stopped)" } : m)),
    );
  };

  const sendMessage = async (overrideText?: string) => {
    const text = (overrideText ?? input).trim();
    if (!text || sending) return;
    const activeEpoch = epochRef.current;
    const activeHarnessId = selectedHarness || currentHarness?.id || undefined;
    const activeLabel = (currentHarness?.display_name || activeHarnessId || "Agent").toUpperCase();
    const chosenOption = availableModels.find(
      (m) => modelKey(m) === selectedModel || modelMatchesConfigured(m, selectedModel),
    );

    setInput("");
    setSending(true);

    const userMsg: ChatMsg = { id: `u_${Date.now()}`, role: "user", text };
    const assistantId = `a_${Date.now() + 1}`;
    setMessages((prev) => [
      ...prev,
      userMsg,
      { id: assistantId, role: "assistant", text: "", harnessLabel: activeLabel, tools: [], streaming: true },
    ]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const reqBody: Record<string, unknown> = {
        message: text,
        session_id: sessionId,
        panel_path: currentUrl,
      };
      if (activeHarnessId) reqBody.harness = activeHarnessId;
      if (selectedModel) {
        if (chosenOption) {
          reqBody.model = chosenOption.id;
          if (chosenOption.provider) reqBody.provider = chosenOption.provider;
        } else {
          reqBody.model = selectedModel;
        }
      }

      const resp = await fetch(`/api/v1/datasets/${dataset}/agent/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(reqBody),
        signal: controller.signal,
      });
      if (!resp.ok || !resp.body) {
        const errTxt = await resp.text();
        throw new Error(`${resp.status}: ${errTxt}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done || epochRef.current !== activeEpoch) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";

        for (const raw of lines) {
          if (epochRef.current !== activeEpoch) break;
          const trimmed = raw.trim();
          if (!trimmed) continue;
          let ev: {
            type?: string;
            text?: string;
            name?: string;
            call_id?: string;
            sql?: string;
            status?: string;
            session_id?: string;
            resumable?: boolean;
            error?: string;
            chart?: { title?: string; description?: string; sql?: string; mosaic_spec?: Record<string, unknown> };
          };
          try {
            ev = JSON.parse(trimmed);
          } catch {
            continue;
          }
          if (ev.type === "session") {
            if (ev.resumable === false) {
              setSessionId(null);
              setSessionResumable(false);
            } else if (ev.session_id) {
              setSessionId(ev.session_id);
              setSessionResumable(true);
            }
          } else if (ev.type === "status" && ev.status) {
            const st = ev.status;
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, status: st } : m)),
            );
          } else if (ev.type === "tool" && ev.name) {
            const tname = ev.name;
            const callId = ev.call_id;
            setMessages((prev) =>
              prev.map((m) => {
                if (m.id !== assistantId) return m;
                const existing = m.tools ?? [];
                if (callId && existing.some((t) => t.callId === callId)) return m;
                return { ...m, tools: [...existing, { name: tname, callId }] };
              }),
            );
          } else if (ev.type === "tool_sql" && ev.name && ev.sql) {
            const tname = ev.name;
            const callId = ev.call_id;
            const sql = ev.sql;
            setMessages((prev) =>
              prev.map((m) => {
                if (m.id !== assistantId) return m;
                const tools = [...(m.tools ?? [])];
                if (callId) {
                  const idx = tools.findIndex((t) => t.callId === callId);
                  if (idx >= 0) tools[idx] = { ...tools[idx], sql };
                  else tools.push({ name: tname, callId, sql });
                } else {
                  const idx = tools.findIndex((t) => t.name === tname && !t.sql);
                  if (idx >= 0) tools[idx] = { ...tools[idx], sql };
                  else if (!tools.some((t) => t.name === tname && t.sql === sql)) {
                    tools.push({ name: tname, sql });
                  }
                }
                return { ...m, tools };
              }),
            );
          } else if (ev.type === "chart" && ev.chart?.mosaic_spec && ev.chart.title) {
            onPreviewChart?.({
              title: ev.chart.title,
              description: ev.chart.description,
              sql: ev.chart.sql,
              mosaic_spec: ev.chart.mosaic_spec,
            });
          } else if (ev.type === "delta" && ev.text) {
            const chunk = ev.text;
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, text: m.text + chunk } : m)),
            );
          } else if (ev.type === "error") {
            const errMsg = ev.error || "Agent error";
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      streaming: false,
                      status: undefined,
                      text: m.text ? `${m.text}\n\nError: ${errMsg}` : `Error: ${errMsg}`,
                    }
                  : m,
              ),
            );
          } else if (ev.type === "done") {
            if (ev.resumable === false) {
              setSessionId(null);
              setSessionResumable(false);
            } else if (ev.session_id) {
              setSessionId(ev.session_id);
              setSessionResumable(true);
            }
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, streaming: false, status: undefined } : m)),
            );
          }
        }
      }
      if (epochRef.current === activeEpoch) {
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantId ? { ...m, streaming: false } : m)),
        );
      }
    } catch (err) {
      if ((err as Error).name !== "AbortError" && epochRef.current === activeEpoch) {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  streaming: false,
                  text: `Error: ${err instanceof Error ? err.message : String(err)}`,
                }
              : m,
          ),
        );
      }
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
      if (epochRef.current === activeEpoch) setSending(false);
    }
  };

  const addDraftToDashboard = async (draft: DraftChart) => {
    await api.pinChart(dataset, {
      slug: draft.slug,
      title: draft.title,
      description: draft.description,
      sql: draft.sql,
      mosaic_spec: draft.mosaic_spec,
    });
    onDismissDraft(draft.id);
    await load();
  };

  const addDefaultBreakdown = async () => {
    const ch = defaultCharts["model-breakdown"];
    if (!ch?.mosaic_spec) return;
    await api.pinChart(dataset, {
      slug: "model-breakdown",
      title: ch.title,
      sql: ch.sql,
      mosaic_spec: ch.mosaic_spec,
    });
    await load();
  };

  const removeChart = async (slug: string) => {
    await api.unpinChart(dataset, slug);
    await load();
  };

  const handleDashboardDrop = async (e: React.DragEvent) => {
    e.preventDefault();
    setDropActive(false);

    const draftRaw = e.dataTransfer.getData(MIME_DRAFT_CHART);
    if (!draftRaw) return;
    try {
      const parsed = JSON.parse(draftRaw) as { id: string };
      const draft = draftCharts.find((d) => d.id === parsed.id);
      if (draft) {
        await addDraftToDashboard(draft);
      }
    } catch {
      // ignore malformed payload
    }
  };

  const handleCardReorderDrop = (e: React.DragEvent, targetSlug: string) => {
    const draggedSlug = e.dataTransfer.getData(MIME_SAVED_SLUG);
    if (!draggedSlug || draggedSlug === targetSlug) return;
    e.preventDefault();
    e.stopPropagation();
    setSavedCharts((prev) => {
      const fromIdx = prev.findIndex((c) => c.slug === draggedSlug);
      const toIdx = prev.findIndex((c) => c.slug === targetSlug);
      if (fromIdx < 0 || toIdx < 0) return prev;
      const next = [...prev];
      const [moved] = next.splice(fromIdx, 1);
      next.splice(toIdx, 0, moved);
      return next;
    });
  };

  const activeHarnessName = currentHarness?.display_name || "Agent";
  const activeHarnessAvailable =
    currentHarness ? currentHarness.available : agentStatus ? agentStatus.any_available : null;

  return (
    <div className="dashboard-split">
      {/* Left column: Full-height streaming local agent chat */}
      <section className="chat-pane">
        <div className="chat-header" style={{ flexWrap: "wrap" }}>
          <h3 className="serif" style={{ margin: 0, fontSize: 16 }}>
            Agent
          </h3>
          {agentStatus && agentStatus.harnesses.length > 0 ? (
            <select
              aria-label="Agent harness"
              value={selectedHarness}
              onChange={(e) => handleHarnessChange(e.target.value)}
              className="mono"
              style={{
                fontSize: 11,
                padding: "2px 6px",
                borderRadius: 4,
                border: "1px solid var(--border)",
                background: "var(--surface)",
                color: "var(--ink)",
                maxWidth: 150,
              }}
            >
              {agentStatus.harnesses.map((h) => (
                <option key={h.id} value={h.id}>
                  {h.display_name}
                  {h.available ? "" : " (missing)"}
                </option>
              ))}
            </select>
          ) : (
            <span className="soft mono" style={{ fontSize: 11 }}>
              {activeHarnessName}
            </span>
          )}
          {currentHarness?.available && currentHarness.capabilities.model_selection && (
            <select
              aria-label="Agent model"
              value={selectedModel}
              onChange={(e) => handleModelChange(e.target.value)}
              className="mono"
              disabled={loadingModels && availableModels.length === 0}
              title={selectedModel || `${activeHarnessName} default model`}
              style={{
                fontSize: 11,
                padding: "2px 6px",
                borderRadius: 4,
                border: "1px solid var(--border)",
                background: "var(--surface)",
                color: "var(--ink)",
                maxWidth: 195,
              }}
            >
              <option value="">
                {loadingModels ? "Loading models…" : "Default model"}
              </option>
              {selectedModel &&
                !availableModels.some(
                  (m) => modelKey(m) === selectedModel || modelMatchesConfigured(m, selectedModel),
                ) && (
                <option value={selectedModel}>{selectedModel}</option>
              )}
              {availableModels.map((m) => {
                const key = modelKey(m);
                return (
                  <option key={key} value={key}>
                    {m.label}
                  </option>
                );
              })}
            </select>
          )}
          <div style={{ flex: 1 }} />
          {(sessionId || messages.length > 0) && (
            <button className="btn btn-sm btn-ghost" onClick={resetConversation}>
              New chat
            </button>
          )}
        </div>
        {modelsError && currentHarness?.available && (
          <div
            className="mono soft"
            style={{
              fontSize: 10.5,
              padding: "4px 14px",
              borderBottom: "1px solid var(--border)",
              background: "var(--subtle)",
            }}
          >
            Model list unavailable ({modelsError}) — using Default model.
          </div>
        )}
        {(!sessionResumable || currentHarness?.capabilities.session_resume === false) &&
          currentHarness?.available && (
            <div
              className="mono soft"
              style={{
                fontSize: 10.5,
                padding: "4px 14px",
                borderBottom: "1px solid var(--border)",
                background: "var(--subtle)",
              }}
            >
              {activeHarnessName} does not support ACP session resume — follow-up messages start a fresh session.
            </div>
          )}

        {activeHarnessAvailable === false ? (
          <div className="chat-feed">
            <p className="muted" style={{ margin: 0, fontSize: 13 }}>
              {currentHarness
                ? `Local ${currentHarness.display_name} CLI (\`${currentHarness.binary_name}\`) was not found on this host.`
                : "No local ACP agent (`opencode`, `gemini`, `pi-acp`, `codex-acp`, `claude-agent-acp`) or `pi` CLI was found on this machine."}
              {agentStatus?.any_available
                ? " Pick another installed harness above, or connect an external MCP agent:"
                : " Install Pi, Codex, or Claude Code locally, or connect any MCP client to the autopsy server:"}
            </p>
            {currentHarness?.reason && (
              <p className="soft mono" style={{ margin: 0, fontSize: 11.5 }}>
                {currentHarness.reason}
              </p>
            )}
            <pre className="code-block" style={{ fontSize: 11.5 }}>
              {`AUTOPSY_URL="${window.location.origin}" uv run --no-sync autopsy mcp`}
            </pre>
          </div>
        ) : (
          <>
            <div className="chat-feed">
              {messages.length === 0 && draftCharts.length === 0 && (
                <div style={{ display: "flex", flexDirection: "column", gap: 10, padding: "12px 2px" }}>
                  <p className="muted" style={{ margin: 0, fontSize: 13 }}>
                    Ask {activeHarnessName} about <code>{dataset}</code> — inspect traces, run SQL,
                    or generate Mosaic charts and drag them onto the dashboard on the right.
                  </p>
                  <div className="chip-row">
                    {[
                      "Summarize failure rates by model",
                      "Chart turn count distribution for failed runs",
                      "Which tasks fail across all models?",
                    ].map((prompt) => (
                      <button
                        key={prompt}
                        className="chip"
                        onClick={() => void sendMessage(prompt)}
                      >
                        {prompt}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {messages.map((m) => (
                <div
                  key={m.id}
                  style={{
                    padding: "10px 14px",
                    borderRadius: 6,
                    background: m.role === "user" ? "var(--subtle)" : "var(--surface)",
                    border: "1px solid var(--border)",
                  }}
                >
                  <div className="mono soft" style={{ fontSize: 10.5, marginBottom: 4 }}>
                    {m.role === "user" ? "YOU" : (m.harnessLabel || activeHarnessName.toUpperCase())}
                  </div>
                  {m.role === "assistant" ? (
                    m.text ? <MarkdownView text={m.text} /> : null
                  ) : (
                    <div style={{ fontSize: 13, lineHeight: 1.55, whiteSpace: "pre-wrap" }}>{m.text}</div>
                  )}
                  {m.tools && m.tools.length > 0 && (
                    <div style={{ marginTop: m.text ? 8 : 0 }}>
                      {m.tools.some((t) => !t.sql) && (
                        <div className="chip-row" style={{ marginBottom: m.tools.some((t) => t.sql) ? 6 : 0 }}>
                          {Array.from(
                            m.tools
                              .filter((t) => !t.sql)
                              .reduce((acc, t) => acc.set(t.name, (acc.get(t.name) ?? 0) + 1), new Map<string, number>()),
                          ).map(([name, count]) => (
                            <span key={name} className="chip chip-static mono" style={{ fontSize: 10.5 }}>
                              {count > 1 ? `${name} ×${count}` : name}
                            </span>
                          ))}
                        </div>
                      )}
                      {m.tools
                        .filter((t) => t.sql)
                        .map((t, i) => (
                          <div key={`${t.name}-sql-${i}`} style={{ marginTop: i === 0 ? 0 : 6 }}>
                            <div className="mono soft" style={{ fontSize: 10.5, marginBottom: 3 }}>
                              {t.name}
                            </div>
                            <pre
                              className="code-block"
                              style={{ fontSize: 11, maxHeight: 200, overflow: "auto" }}
                            >
                              {t.sql}
                            </pre>
                          </div>
                        ))}
                    </div>
                  )}
                  {m.streaming && (
                    <div
                      className="mono"
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 6,
                        marginTop: 8,
                        fontSize: 10.5,
                        color: "var(--ink-muted)",
                      }}
                    >
                      <span className="pulse-dot" style={{ background: "var(--crimson)" }} />
                      {m.status || (m.text ? "streaming…" : m.tools?.length ? "running tools…" : "thinking…")}
                    </div>
                  )}
                </div>
              ))}

              {/* Live Quail GPU AI-SQL progress + streaming row preview */}
              {sqlProgress && (
                <div
                  className="filter-box"
                  style={{
                    background: "var(--subtle)",
                    borderColor:
                      sqlProgress.status === "error"
                        ? "var(--crimson)"
                        : sqlProgress.status === "done"
                          ? "var(--border)"
                          : "var(--border-strong)",
                    padding: "10px 12px",
                  }}
                >
                  <div
                    className="mono"
                    style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 11, marginBottom: 6 }}
                  >
                    {(sqlProgress.status === "running" || sqlProgress.status === "streaming") && (
                      <span className="pulse-dot" style={{ background: "#137a45" }} />
                    )}
                    <strong style={{ fontSize: 11.5 }}>
                      {sqlProgress.status === "running"
                        ? "Quail GPU · running query…"
                        : sqlProgress.status === "streaming"
                          ? "Quail GPU · streaming rows…"
                          : sqlProgress.status === "error"
                            ? "Quail GPU · query error"
                            : "Quail GPU · completed"}
                    </strong>
                    <span className="soft">
                      {sqlProgress.total_rows > 0
                        ? `${sqlProgress.rows_done} / ${sqlProgress.total_rows} rows · `
                        : sqlProgress.rows_done > 0
                          ? `${sqlProgress.rows_done} rows · `
                          : ""}
                      {(sqlProgress.status === "running" || sqlProgress.status === "streaming"
                        ? liveElapsed
                        : sqlProgress.elapsed_s
                      ).toFixed(1)}
                      s{sqlProgress.model ? ` · ${sqlProgress.model}` : ""}
                    </span>
                    {sqlStalled && (
                      <span className="mono" style={{ color: "var(--crimson)", fontSize: 11 }}>
                        no updates for {Math.round(sqlSilentFor)}s (query process may have stopped)
                      </span>
                    )}
                    <div style={{ flex: 1 }} />
                    {sqlProgress.sql && (
                      <button
                        className="btn btn-sm btn-ghost"
                        style={{ height: 20, padding: "0 6px", fontSize: 10.5 }}
                        onClick={() => setShowSql((v) => !v)}
                      >
                        {showSql ? "Hide query" : "Show query"}
                      </button>
                    )}
                    {onDismissSqlProgress && (
                      <button
                        className="btn btn-sm btn-ghost"
                        style={{ height: 20, padding: "0 6px", fontSize: 10.5 }}
                        onClick={onDismissSqlProgress}
                      >
                        Dismiss
                      </button>
                    )}
                  </div>
                  <div
                    style={{
                      height: 4,
                      borderRadius: 2,
                      background: "var(--border)",
                      overflow: "hidden",
                      marginBottom: sqlProgress.sample_rows && sqlProgress.sample_rows.length > 0 ? 8 : 0,
                    }}
                  >
                    {(sqlProgress.status === "running" || sqlProgress.status === "streaming") &&
                    (sqlProgress.rows_done === 0 || sqlProgress.total_rows === 0) ? (
                      <div
                        className="progress-indeterminate"
                        style={{ background: "#137a45" }}
                      />
                    ) : (
                      <div
                        style={{
                          height: "100%",
                          width: `${
                            sqlProgress.status === "done"
                              ? 100
                              : sqlProgress.total_rows > 0
                                ? Math.min(100, Math.round((100 * sqlProgress.rows_done) / sqlProgress.total_rows))
                                : 15
                          }%`,
                          background: sqlProgress.status === "error" ? "var(--crimson)" : "#137a45",
                          transition: "width 180ms ease-out",
                        }}
                      />
                    )}
                  </div>
                  {showSql && sqlProgress.sql && (
                    <pre className="code-block" style={{ fontSize: 11, margin: "6px 0 8px", maxHeight: 220, overflow: "auto" }}>
                      {sqlProgress.sql}
                    </pre>
                  )}
                  {sqlProgress.error && (
                    <div className="mono" style={{ fontSize: 11, color: "var(--crimson)", marginTop: 6 }}>
                      {sqlProgress.error}
                    </div>
                  )}
                  {sqlProgress.sample_rows && sqlProgress.sample_rows.length > 0 && (
                    <div style={{ overflowX: "auto", maxHeight: 150, overflowY: "auto" }}>
                      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
                        <thead>
                          <tr>
                            {Object.keys(sqlProgress.sample_rows[0])
                              .slice(0, 6)
                              .map((col) => (
                                <th
                                  key={col}
                                  className="mono soft"
                                  style={{
                                    textAlign: "left",
                                    padding: "3px 6px",
                                    borderBottom: "1px solid var(--border)",
                                    fontWeight: 500,
                                  }}
                                >
                                  {col}
                                </th>
                              ))}
                          </tr>
                        </thead>
                        <tbody>
                          {sqlProgress.sample_rows.map((row, rIdx) => (
                            <tr key={rIdx}>
                              {Object.keys(sqlProgress.sample_rows![0])
                                .slice(0, 6)
                                .map((col) => {
                                  const raw = row[col];
                                  const txt =
                                    typeof raw === "boolean"
                                      ? raw
                                        ? "true"
                                        : "false"
                                      : raw === null || raw === undefined
                                        ? "—"
                                        : String(raw);
                                  return (
                                    <td
                                      key={col}
                                      className="mono"
                                      style={{
                                        padding: "3px 6px",
                                        borderBottom: "1px solid var(--border)",
                                        maxWidth: 160,
                                        overflow: "hidden",
                                        textOverflow: "ellipsis",
                                        whiteSpace: "nowrap",
                                      }}
                                      title={txt}
                                    >
                                      {txt}
                                    </td>
                                  );
                                })}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )}

              {/* Draggable charts generated by the agent during chat */}
              {draftCharts.map((draft) => (
                <div
                  key={draft.id}
                  draggable
                  onDragStart={(e) => {
                    e.dataTransfer.setData(MIME_DRAFT_CHART, JSON.stringify({ id: draft.id }));
                    e.dataTransfer.effectAllowed = "copy";
                  }}
                  className="filter-box drag-card"
                  style={{ borderColor: "var(--crimson)" }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
                    <span className="drag-handle" title="Drag onto Dashboard">
                      ⋮⋮ drag
                    </span>
                    <strong className="serif" style={{ fontSize: 14, flex: 1, minWidth: 0 }}>
                      {draft.title}
                    </strong>
                    <button
                      className="btn btn-sm btn-primary"
                      onClick={() => void addDraftToDashboard(draft)}
                    >
                      Add to dashboard &rarr;
                    </button>
                    <button className="btn btn-sm btn-ghost" onClick={() => onDismissDraft(draft.id)}>
                      &times;
                    </button>
                  </div>
                  {draft.description && (
                    <p className="muted" style={{ margin: "0 0 8px", fontSize: 12 }}>
                      {draft.description}
                    </p>
                  )}
                  <div style={{ overflowX: "auto" }}>
                    <MosaicChart dataset={dataset} spec={draft.mosaic_spec} />
                  </div>
                </div>
              ))}

              <div ref={feedEndRef} />
            </div>

            <div className="chat-composer">
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) void sendMessage();
                }}
                placeholder={`Ask ${activeHarnessName} about ${dataset}…`}
                style={{ flex: 1, minWidth: 0 }}
              />
              {sending ? (
                <button className="btn btn-sm" onClick={stopGeneration}>
                  Stop
                </button>
              ) : (
                <button
                  className="btn btn-sm btn-primary"
                  disabled={!input.trim()}
                  onClick={() => void sendMessage()}
                >
                  Send
                </button>
              )}
            </div>
          </>
        )}
      </section>

      {/* Right column: Dashboard (saved Mosaic charts, drop target for chat charts) */}
      <section style={{ display: "flex", flexDirection: "column", gap: 12, minWidth: 0 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <h3 className="serif" style={{ margin: 0, fontSize: 18 }}>
            Dashboard
          </h3>
          <span className="muted mono" style={{ fontSize: 11.5 }}>
            {savedCharts.length + draftCharts.length} chart
            {savedCharts.length + draftCharts.length === 1 ? "" : "s"}
          </span>
          <div style={{ flex: 1 }} />
          <div style={{ display: "flex", gap: 14, fontSize: 12 }} className="mono">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <span style={{ width: 10, height: 10, borderRadius: 2, background: "#c41230", display: "inline-block" }} />
              fail
            </span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <span style={{ width: 10, height: 10, borderRadius: 2, background: "#137a45", display: "inline-block" }} />
              pass
            </span>
          </div>
        </div>

        <div
          className={`dashboard-dropzone ${dropActive ? "is-over" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            if (!dropActive) setDropActive(true);
          }}
          onDragLeave={(e) => {
            if (e.currentTarget === e.target) setDropActive(false);
          }}
          onDrop={(e) => void handleDashboardDrop(e)}
        >
          {savedCharts.length === 0 && draftCharts.length === 0 ? (
            <div style={{ padding: "56px 24px", textAlign: "center" }}>
              <h4 className="serif" style={{ margin: "0 0 6px", fontSize: 16 }}>
                {dropActive ? "Drop chart to add to Dashboard" : "Your dashboard is empty"}
              </h4>
              <p className="muted" style={{ margin: "0 0 16px", fontSize: 13 }}>
                Ask the Agent on the left to generate a Mosaic chart, then drag it here to keep it.
              </p>
              {defaultCharts["model-breakdown"]?.mosaic_spec && (
                <button className="btn btn-sm" onClick={() => void addDefaultBreakdown()}>
                  + Add default breakdown
                </button>
              )}
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              {dropActive && (
                <div className="callout" style={{ textAlign: "center", fontWeight: 500 }}>
                  Drop chart to add to Dashboard
                </div>
              )}
              {draftCharts.map((draft) => (
                <div key={draft.id} className="filter-box" style={{ borderColor: "var(--crimson)" }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
                    <h4 className="serif" style={{ margin: 0, fontSize: 16, flex: 1, minWidth: 0 }}>
                      {draft.title}
                    </h4>
                    <button className="btn btn-sm btn-primary" onClick={() => void addDraftToDashboard(draft)}>
                      Keep
                    </button>
                    <button className="btn btn-sm btn-ghost" onClick={() => onDismissDraft(draft.id)}>
                      &times;
                    </button>
                  </div>
                  {draft.description && (
                    <p className="muted" style={{ margin: "0 0 8px", fontSize: 13 }}>
                      {draft.description}
                    </p>
                  )}
                  <div style={{ overflowX: "auto" }}>
                    <MosaicChart dataset={dataset} spec={draft.mosaic_spec} />
                  </div>
                </div>
              ))}
              {savedCharts.map((ch) => (
                <div
                  key={ch.slug}
                  draggable
                  onDragStart={(e) => {
                    e.dataTransfer.setData(MIME_SAVED_SLUG, ch.slug);
                    e.dataTransfer.effectAllowed = "move";
                  }}
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={(e) => handleCardReorderDrop(e, ch.slug)}
                  className="filter-box"
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 10 }}>
                    <span className="drag-handle" title="Drag to reorder">
                      ⋮⋮
                    </span>
                    <h4 className="serif" style={{ margin: 0, fontSize: 16 }}>
                      {ch.title}
                    </h4>
                    <div style={{ flex: 1 }} />
                    <button className="btn btn-sm btn-ghost" onClick={() => void removeChart(ch.slug)}>
                      Remove
                    </button>
                  </div>
                  {ch.description && (
                    <p className="muted" style={{ margin: "0 0 10px", fontSize: 13 }}>
                      {ch.description}
                    </p>
                  )}
                  <div style={{ overflowX: "auto" }}>
                    <MosaicChart dataset={dataset} spec={ch.mosaic_spec} />
                  </div>
                  {ch.sql && (
                    <details style={{ marginTop: 10 }}>
                      <summary>Inspect SQL</summary>
                      <pre className="code-block" style={{ marginTop: 8 }}>
                        {ch.sql}
                      </pre>
                    </details>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
