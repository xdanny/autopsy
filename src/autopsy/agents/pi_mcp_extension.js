export default function (pi) {
  const command = process.env.AUTOPSY_MCP_COMMAND;
  const args = JSON.parse(process.env.AUTOPSY_MCP_ARGS_JSON);
  const env = JSON.parse(process.env.AUTOPSY_MCP_ENV_JSON);
  pi.registerMcpServer("autopsy", {
    command, args, env, exposure: "direct", timeout: 600,
    description: "Autopsy trace error-analysis SQL and chart tools",
  });
}

