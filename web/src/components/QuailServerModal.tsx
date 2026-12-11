import { useEffect, useState } from "react";
import { api } from "../api";

interface QuailStatus {
  backend: "quail-local" | "quail-flight" | "quail-modal-http" | "unconfigured";
  quail_backend?: string;
  endpoint: string;
  omlx_base_url?: string;
  splash_max_concurrent?: number;
  local_backends?: string[];
  local_models?: string[];
  model: string;
  device: string;
  has_token: boolean;
  modal_cli_available: boolean;
  modal_worker_present: boolean;
  deploy: {
    status: "idle" | "deploying" | "warming" | "ready" | "failed" | "stopping";
    url: string;
    error: string;
    logs: string[];
  };
}

export function QuailServerModal({
  open,
  onClose,
  onUpdated,
}: {
  open: boolean;
  onClose: () => void;
  onUpdated: () => void;
}) {
  const [status, setStatus] = useState<QuailStatus | null>(null);
  const [endpoint, setEndpoint] = useState("");
  const [localEngine, setLocalEngine] = useState<"splash" | "omlx">("splash");
  const [omlxUrl, setOmlxUrl] = useState("http://127.0.0.1:8000");
  const [splashLanes, setSplashLanes] = useState(4);
  const [localModel, setLocalModel] = useState("qwen4-35b-oq6e-mtp");
  const [token, setToken] = useState("");
  const [model, setModel] = useState("qwen4-35b-a3b-fp8");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");

  const refresh = async () => {
    const st = await api.getQuailStatus();
    setStatus(st);
    setModel((prev) => prev || st.model);
    if (st.omlx_base_url) setOmlxUrl(st.omlx_base_url);
    if (st.splash_max_concurrent) setSplashLanes(st.splash_max_concurrent);
    if (st.quail_backend === "splash" || st.quail_backend === "omlx") {
      setLocalEngine(st.quail_backend);
      if (st.model) setLocalModel(st.model);
    } else if (st.local_backends?.length && !st.local_backends.includes("splash") && st.local_backends.includes("omlx")) {
      setLocalEngine("omlx");
    }
    if (st.endpoint) setEndpoint((prev) => prev || st.endpoint);
    return st;
  };

  useEffect(() => {
    if (!open) return;
    setMsg("");
    void refresh();
  }, [open]);

  // Poll deploy logs while Modal H100 deployment/warmup is running
  useEffect(() => {
    if (!open) return;
    const ds = status?.deploy.status;
    if (ds !== "deploying" && ds !== "warming") return;
    const id = window.setInterval(() => {
      void refresh().then((st) => {
        if (st.deploy.status === "ready") {
          setMsg(`Connected to ${st.endpoint}`);
          onUpdated();
        } else if (st.deploy.status === "failed") {
          setMsg(`Deploy failed: ${st.deploy.error}`);
        }
      });
    }, 1500);
    return () => window.clearInterval(id);
  }, [open, status?.deploy.status]);

  if (!open) return null;

  const handleDeployModal = async () => {
    setBusy(true);
    setMsg("Deploying Modal H100 worker (`modal_worker/app.py`)…");
    try {
      await api.deployModalGpu({ token: token.trim() || undefined, model });
      await refresh();
    } catch (err) {
      setMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleStopModal = async () => {
    setBusy(true);
    setMsg("Stopping Modal app `autopsy-gpu`…");
    try {
      const res = await api.stopModalGpu();
      setMsg(res.output || "Stopped Modal app `autopsy-gpu`.");
      setEndpoint("");
      await refresh();
      onUpdated();
    } catch (err) {
      setMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleConnectLocal = async () => {
    setBusy(true);
    setMsg(`Connecting local Quail (${localEngine}) with ${localModel}…`);
    try {
      const res =
        localEngine === "splash"
          ? await api.connectQuail({
              backend: "splash",
              splash_max_concurrent: splashLanes,
              model: localModel,
              device: "apple-m5-pro-64gb",
              warm: true,
            })
          : await api.connectQuail({
              backend: "omlx",
              omlx_base_url: omlxUrl.trim() || "http://127.0.0.1:8000",
              model: localModel,
              device: "apple-m5-pro-64gb",
              warm: true,
            });
      if (res.probe && !res.probe.ok) {
        setMsg(`Saved local ${localEngine} (${res.model}), but warm probe returned: ${res.probe.error}`);
      } else if (localEngine === "splash") {
        setMsg(
          `Connected direct Splash native · ${res.model} (${res.splash_max_concurrent ?? splashLanes} lanes)`,
        );
      } else {
        setMsg(`Connected local Quail (omlx) · ${res.model} @ ${res.omlx_base_url}`);
      }
      await refresh();
      onUpdated();
    } catch (err) {
      setMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleConnect = async () => {
    if (!endpoint.trim()) return;
    setBusy(true);
    setMsg("Connecting and probing GPU endpoint…");
    try {
      const res = await api.connectQuail({
        endpoint: endpoint.trim(),
        token: token.trim() || undefined,
        model,
        warm: true,
      });
      if (res.probe && !res.probe.ok) {
        setMsg(`Saved endpoint ${res.endpoint}, but health probe returned: ${res.probe.error}`);
      } else {
        setMsg(`Connected to ${res.endpoint} (${res.backend})`);
      }
      await refresh();
      onUpdated();
    } catch (err) {
      setMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleDisconnect = async () => {
    setBusy(true);
    try {
      await api.disconnectQuail();
      setEndpoint("");
      setMsg("Disconnected Quail GPU endpoint.");
      await refresh();
      onUpdated();
    } finally {
      setBusy(false);
    }
  };

  const isDeploying = status?.deploy.status === "deploying" || status?.deploy.status === "warming";
  const isConnected = status && status.backend !== "unconfigured";

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(20, 20, 20, 0.42)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        zIndex: 100,
        padding: 16,
      }}
      onClick={onClose}
    >
      <div
        className="filter-box"
        style={{
          width: "100%",
          maxWidth: 640,
          maxHeight: "88vh",
          overflowY: "auto",
          background: "var(--surface)",
          padding: "20px 22px",
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 14 }}>
          <h3 className="serif" style={{ margin: 0, fontSize: 19 }}>
            Quail GPU Server
          </h3>
          {status && (
            <span
              className="chip chip-static"
              style={{
                background: isConnected ? "#dcfce7" : "#fef3c7",
                color: isConnected ? "#166534" : "#92400e",
                borderColor: isConnected ? "#bbf7d0" : "#fde68a",
              }}
            >
              {isConnected ? `${status.backend} · ${status.model}` : "not connected"}
            </span>
          )}
          <div style={{ flex: 1 }} />
          <button className="btn btn-sm btn-ghost" onClick={onClose}>
            Close
          </button>
        </div>

        {/* Option 0: Local Open Models on Apple Silicon (Direct Splash Native or oMLX HTTP) */}
        <div className="filter-box" style={{ marginBottom: 14, background: "var(--subtle)" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap", marginBottom: 8 }}>
            <strong style={{ fontSize: 13.5 }}>Local Open Models (Apple Silicon)</strong>
            <span className="soft mono" style={{ fontSize: 11 }}>
              backend={localEngine} · apple-m5-pro-64gb
            </span>
          </div>
          <p className="muted" style={{ margin: "0 0 10px", fontSize: 12.5 }}>
            {localEngine === "splash"
              ? "Drives Splash serve-native directly: zero-decode AI.IF option scoring, bitmask/forced-token AI.CLASSIFY & AI.EXTRACT, and DFlash2 speculative decoding ($0/hr)."
              : "Runs real Quail AI-SQL locally in-process against your running oMLX HTTP server with prefix KV caching ($0/hr)."}
          </p>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 8, marginBottom: 10 }}>
            <label style={{ fontSize: 12 }}>
              <span className="muted" style={{ display: "block", marginBottom: 3 }}>
                Local Engine
              </span>
              <select
                value={localEngine}
                onChange={(e) => setLocalEngine(e.target.value as "splash" | "omlx")}
                style={{ width: "100%" }}
              >
                <option value="splash">Direct Splash Native</option>
                <option value="omlx">Local oMLX HTTP</option>
              </select>
            </label>
            <label style={{ fontSize: 12 }}>
              <span className="muted" style={{ display: "block", marginBottom: 3 }}>
                Local Model
              </span>
              <select
                value={localModel}
                onChange={(e) => setLocalModel(e.target.value)}
                style={{ width: "100%" }}
              >
                {(status?.local_models?.length ? status.local_models : ["qwen4-35b-oq6e-mtp", "inkling-2-mini-native"]).map(
                  (m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ),
                )}
              </select>
            </label>
            {localEngine === "splash" ? (
              <label style={{ fontSize: 12 }}>
                <span className="muted" style={{ display: "block", marginBottom: 3 }}>
                  Concurrent Lanes
                </span>
                <select
                  value={splashLanes}
                  onChange={(e) => setSplashLanes(Number(e.target.value))}
                  style={{ width: "100%" }}
                >
                  {[1, 2, 3, 4, 5, 6, 7, 8].map((n) => (
                    <option key={n} value={n}>
                      {n === 4 ? "4 lanes (default)" : n === 8 ? "8 lanes (max)" : `${n} lane${n === 1 ? "" : "s"}`}
                    </option>
                  ))}
                </select>
              </label>
            ) : (
              <label style={{ fontSize: 12 }}>
                <span className="muted" style={{ display: "block", marginBottom: 3 }}>
                  oMLX Server URL
                </span>
                <input
                  type="text"
                  value={omlxUrl}
                  onChange={(e) => setOmlxUrl(e.target.value)}
                  placeholder="http://127.0.0.1:8000"
                  style={{ width: "100%" }}
                />
              </label>
            )}
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <button
              className="btn btn-sm btn-primary"
              disabled={busy || isDeploying}
              onClick={() => void handleConnectLocal()}
            >
              {status?.quail_backend === localEngine
                ? `Reconnect Local ${localEngine === "splash" ? "Splash" : "oMLX"}`
                : `Connect Local ${localEngine === "splash" ? "Splash" : "oMLX"}`}
            </button>
            {(status?.quail_backend === "splash" || status?.quail_backend === "omlx") && (
              <button
                className="btn btn-sm btn-ghost"
                disabled={busy || isDeploying}
                onClick={() => void handleDisconnect()}
              >
                Disconnect
              </button>
            )}
          </div>
        </div>

        {/* Option 1: One-click Modal H100 */}
        <div className="filter-box" style={{ marginBottom: 14, background: "var(--subtle)" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap", marginBottom: 8 }}>
            <strong style={{ fontSize: 13.5 }}>Modal H100 GPU</strong>
            <span className="soft mono" style={{ fontSize: 11 }}>
              modal_worker/app.py · {model}
            </span>
          </div>
          <p className="muted" style={{ margin: "0 0 10px", fontSize: 12.5 }}>
            One click: creates a private Modal auth secret, deploys <code>modal_worker/app.py</code> with
            your local Modal login, warms an H100 container, and saves the connection across restarts.
            Containers scale to zero after 15 minutes idle.
          </p>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <button
              className="btn btn-sm btn-primary"
              disabled={busy || isDeploying || !status?.modal_cli_available}
              onClick={() => void handleDeployModal()}
            >
              {status?.deploy.status === "deploying"
                ? "Deploying Modal H100…"
                : status?.deploy.status === "warming"
                  ? "Warming H100 GPU…"
                  : isConnected
                    ? "Redeploy & warm Modal H100"
                    : "Start Modal H100 GPU"}
            </button>
            {status?.modal_cli_available && (
              <button
                className="btn btn-sm btn-ghost"
                disabled={busy || isDeploying}
                onClick={() => void handleStopModal()}
              >
                Stop Modal GPU app
              </button>
            )}
            {isConnected && status?.endpoint && (
              <button
                className="btn btn-sm btn-ghost"
                disabled={busy || isDeploying}
                onClick={() => void handleDisconnect()}
              >
                Disconnect
              </button>
            )}
            {!status?.modal_cli_available && (
              <span className="mono muted" style={{ fontSize: 11.5 }}>
                Install Modal CLI first: <code>uv pip install modal &amp;&amp; modal setup</code>
              </span>
            )}
          </div>
          {isConnected && status?.endpoint && (
            <div className="mono soft" style={{ fontSize: 11, marginTop: 8, wordBreak: "break-all" }}>
              Connected: {status.endpoint}
            </div>
          )}
          {status && status.deploy.logs.length > 0 && (
            <pre
              className="code-block"
              style={{ marginTop: 10, maxHeight: 160, overflowY: "auto", fontSize: 11 }}
            >
              {status.deploy.logs.join("\n")}
            </pre>
          )}
        </div>

        {/* Option 2: Connect existing Modal URL or self-hosted quail-server */}
        <details className="filter-box" style={{ marginBottom: 12 }}>
          <summary style={{ fontSize: 13, fontWeight: 600, cursor: "pointer" }}>
            Advanced: connect an existing Modal URL or self-hosted <code>quail-server</code>
          </summary>
          <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 10 }}>
            <label style={{ fontSize: 12 }}>
              <span className="muted" style={{ display: "block", marginBottom: 3 }}>
                Endpoint URL (<code>https://...modal.run</code> or <code>grpc://127.0.0.1:50051</code>)
              </span>
              <input
                type="text"
                value={endpoint}
                onChange={(e) => setEndpoint(e.target.value)}
                placeholder="https://<workspace>--autopsy-gpu-quailworker-web.modal.run"
                style={{ width: "100%" }}
              />
            </label>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
              <label style={{ fontSize: 12 }}>
                <span className="muted" style={{ display: "block", marginBottom: 3 }}>
                  Bearer token (<code>QUAIL_SERVER_TOKEN</code>, optional)
                </span>
                <input
                  type="password"
                  value={token}
                  onChange={(e) => setToken(e.target.value)}
                  placeholder={status?.has_token ? "•••••••• (configured)" : "optional"}
                  style={{ width: "100%" }}
                />
              </label>
              <label style={{ fontSize: 12 }}>
                <span className="muted" style={{ display: "block", marginBottom: 3 }}>
                  Model
                </span>
                <select value={model} onChange={(e) => setModel(e.target.value)} style={{ width: "100%" }}>
                  <option value="qwen4-35b-a3b-fp8">qwen4-35b-a3b-fp8 (H100/B200)</option>
                  <option value="qwen3.8-27b-fp8">qwen3.8-27b-fp8</option>
                  <option value="qwen3.5-27b-fp8">qwen3.5-27b-fp8</option>
                  <option value="qwen3-4b-fp8">qwen3-4b-fp8</option>
                </select>
              </label>
            </div>
            <div style={{ display: "flex", gap: 8, marginTop: 4 }}>
              <button
                className="btn btn-sm btn-primary"
                disabled={busy || !endpoint.trim()}
                onClick={() => void handleConnect()}
              >
                Connect &amp; warm GPU
              </button>
            </div>
          </div>
        </details>

        {msg && (
          <div className="callout info mono" style={{ fontSize: 11.5 }}>
            {msg}
          </div>
        )}
      </div>
    </div>
  );
}
