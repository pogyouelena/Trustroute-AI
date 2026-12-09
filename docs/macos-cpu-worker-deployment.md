# macOS 远程 CPU Worker 部署指南 — TrustRoute AI Stage 5.1 / 5.2

本文只覆盖 macOS 侧的软件环境、SSH 隧道、Worker 配置、注册和任务验收。硬件准备不在此文件。

## 1. 本机角色

macOS 电脑只作为远程 CPU Worker：

- 负责执行 Controller 派发的 CPU Classification 任务；
- 使用现有 `scripts/run_worker.py`；
- 通过 SSH 隧道访问 Windows Controller；
- **不运行** Controller、SQLite 或 SSH Server；
- **不保存** Windows 管理员 Token、Task Encryption Key 或数据库文件。

```text
macOS CPU Worker
      │
      │ SSH 加密隧道
      ▼
Windows 127.0.0.1:8000
Controller + SQLite
```

Mac 上的 Worker 使用：

```text
WORKER_CONTROLLER_URL=http://127.0.0.1:8443
```

8443 是 Mac 本机的 SSH 转发端口，实际目标为 Windows 的 `127.0.0.1:8000`。

## 2. 前置条件

- macOS 与 Terminal 可用；
- 已取得 Windows 提供的**完整、相同的 Git Commit Hash**；
- 已取得 Windows 端为 `mac-cpu-01` 配置的 64 位十六进制 Worker Secret；
- 已取得 Windows 的**真实有线 IPv4 地址**（不是 Wi-Fi 地址）；
- 已核对 Windows SSH 主机指纹；
- Windows 已安装并启动 OpenSSH Server；
- Windows Controller 已启动；
- Windows 已准备好批准 Trust。

首次部署只使用 CPU，不需要 CUDA、NVIDIA 驱动或 PyTorch GPU 环境。

## 3. 检查 macOS 环境

在 Terminal 执行：

```bash
sw_vers
uname -m
git --version
python3 --version
```

`uname -m` 结果说明：

- `arm64`：Apple Silicon；
- `x86_64`：Intel，或终端运行在 Rosetta 兼容模式。

建议检查网络接口：

```bash
networksetup -listallhardwareports
ifconfig
```

找到有线网卡，例如 `en5`，确认 IPv4：

```bash
ipconfig getifaddr en5
```

使用实际接口名称，不要直接照抄 `en5`。

## 4. 取得项目并同步版本

### 4.1 使用 Windows 确认的仓库地址

```bash
mkdir -p ~/Projects
cd ~/Projects
git clone <APPROVED_REPOSITORY_URL> TrustRoute-AI
cd TrustRoute-AI
git fetch origin
git switch feature/controller-integration
```

如果你使用 Windows 上确认过的其他分支，按实际分支切换。

### 4.2 切换到同一个 Commit

查看 Mac 当前 HEAD：

```bash
git rev-parse HEAD
```

它必须与 Windows 保存的 Commit Hash 完全一致。

如果不同，使用 Windows 提供的完整 Hash：

```bash
git checkout --detach <APPROVED_COMMIT_HASH>
git rev-parse HEAD
```

在 Windows 已提交 Stage 5.1 之前，不要让 Mac 使用不一致的版本。

### 4.3 确认没有被 Git 跟踪的敏感文件

```bash
git status -sb
git check-ignore .env.worker.lan
```

`git check-ignore` 应输出 `.env.worker.lan`。如果没有被忽略，先停止并修正本地忽略规则，再写入真实 Secret。

## 5. 安装 Python 和环境

项目当前使用 Python 3.14.7。优先使用 Python 3.14 系列，减少版本差异。

### 5.1 检查 Python

```bash
python3.14 --version
```

如果 macOS 上没有 Python 3.14，请不要静默改用其他大版本；记录实际错误并确认兼容方案后再继续。

### 5.2 创建虚拟环境

```bash
cd ~/Projects/TrustRoute-AI
python3.14 -m venv .venv
source .venv/bin/activate

python --version
which python
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

要求：

- `which python` 必须指向项目 `.venv/bin/python`；
- `python -m pip check` 输出 `No broken requirements found`；
- 如果 Apple Silicon/Intel 上出现依赖安装问题，记录完整错误，不要直接修改项目全部依赖或绕过版本限制。

本阶段不需要安装 CUDA、NVIDIA 驱动或 PyTorch。

## 6. 生成 SSH 密钥

在 Mac Terminal：

```bash
mkdir -p ~/.ssh
chmod 700 ~/.ssh

ssh-keygen -t ed25519 \
  -f ~/.ssh/trustroute_lan \
  -C "trustroute-mac"
```

建议设置密钥口令。

生成文件：

| 文件 | 用途 |
|---|---|
| `~/.ssh/trustroute_lan` | Mac 私钥，仅保留在 Mac |
| `~/.ssh/trustroute_lan.pub` | 公钥，交给 Windows |

查看公钥：

```bash
cat ~/.ssh/trustroute_lan.pub
```

只把公钥通过可信方式交给 Windows 操作者。**绝对不要传输私钥。**

## 7. 核对 Windows SSH 主机指纹

Windows 管理员提供 SHA256 主机指纹，例如：

```text
SHA256:XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
```

第一次连接时，SSH 会显示服务器指纹。必须逐字核对一致后再输入：

```text
yes
```

如果指纹不一致，停止连接，重新核验 Windows 主机密钥。不要使用未知来源的 `ssh-keyscan` 结果自动信任。

## 8. 建立 SSH 隧道

在 Mac 的 Terminal 1 执行：

```bash
ssh -N \
  -i ~/.ssh/trustroute_lan \
  -o IdentitiesOnly=yes \
  -L 8443:127.0.0.1:8000 \
  trtunnel@<WINDOWS_WIRED_IP>
```

要求：

- 使用 Windows 的**真实有线 IP**；
- 用户名是 Windows 专用账户 `trtunnel`；
- `-N` 表示不打开远程 shell，仅做转发；
- 首次连接必须核对主机指纹；
- 保持该终端持续运行。

SSH 隧道成功后，终端通常没有任何输出，这是正常的。

### 8.1 检查本地 8443 端口

另开 Terminal 2：

```bash
lsof -nP -iTCP:8443 -sTCP:LISTEN
```

应能看到 SSH 客户端监听 `127.0.0.1:8443`。

## 9. 验证 SSH 隧道

在 Mac 的 Terminal 2：

```bash
curl --fail http://127.0.0.1:8443/health
curl --fail http://127.0.0.1:8443/openapi.json
```

预期：

- `/health` 返回 Controller 健康 JSON；
- `/openapi.json` 返回 FastAPI schema；
- 可以通过隧道访问 Swagger 页面。

浏览器打开：

```text
http://127.0.0.1:8443/docs
```

如果能看到 Windows Controller 的 FastAPI 页面，说明真实跨设备 SSH 隧道已建立。

### 9.1 验证 Controller 没有直接暴露

先检查 Mac 的局域网地址，然后执行：

```bash
nc -vz -G 3 <WINDOWS_WIRED_IP> 8000
```

预期应失败。若 Mac 能通过 Windows 有线 IP 直接访问 8000，说明 Controller 暴露范围不符合安全要求，应停止并让 Windows 侧恢复为只监听 `127.0.0.1:8000`。

## 10. 创建 Worker 配置

在项目目录：

```bash
cd ~/Projects/TrustRoute-AI

cp .env.worker.cpu.example .env.worker.lan
chmod 600 .env.worker.lan
git check-ignore .env.worker.lan
```

编辑：

```bash
nano .env.worker.lan
```

填写：

```text
WORKER_NODE_ID=mac-cpu-01
WORKER_NODE_NAME="Mac CPU Worker"
WORKER_NODE_TYPE=edge_worker
WORKER_CONTROLLER_URL=http://127.0.0.1:8443
WORKER_ENDPOINT=http://<MAC_WIRED_IP>:9101
WORKER_NODE_SECRET=<MAC_CPU_01_SECRET>
WORKER_GPU_INDEX=0
WORKER_HEARTBEAT_INTERVAL=5
WORKER_HTTP_TIMEOUT=10
```

说明：

- `WORKER_NODE_SECRET` 必须与 Windows Controller 中 `mac-cpu-01` 的 Secret 完全一致；
- `WORKER_CONTROLLER_URL` 使用本地隧道地址，不使用 Windows 直接 IP；
- `WORKER_ENDPOINT` 只是节点身份元数据；本阶段不开放 Mac 的 9101 端口；
- 不要把 Admin Token、Task Encryption Key 或数据库配置写进 Mac 配置；
- `.env.worker.lan` 不应进入 Git。

保存 nano：

```text
Control + O
Enter
Control + X
```

## 11. 检查 Worker 配置

使用现有 Python 部署校验器：

```bash
cd ~/Projects/TrustRoute-AI
source .venv/bin/activate
python -m scripts.lan_deployment validate-worker \
  --env-file .env.worker.lan
```

预期：

```json
{
  "ok": true,
  "errors": []
}
```

同时确认：

- `node_id` 是 `mac-cpu-01`；
- `node_type` 是 `edge_worker`；
- `transport` 显示为 `loopback_http_for_secure_tunnel`；
- 不输出真实 Secret。

如果 `ok` 为 `false`，按 `errors` 修正，不要直接启动 Worker。

## 12. 启动 Mac CPU Worker

在 Terminal 2：

```bash
cd ~/Projects/TrustRoute-AI
source .venv/bin/activate

python -m scripts.run_worker \
  --profile cpu \
  --env-file .env.worker.lan
```

保持运行。

预期 Worker 会：

- 读取 Node ID 和 Secret；
- 向 `http://127.0.0.1:8443` 发起注册/心跳；
- 注册 Node；
- 周期性发送认证心跳。

Mac 需要保持两个 Terminal：

| 窗口 | 运行内容 |
|---|---|
| Terminal 1 | SSH 隧道 |
| Terminal 2 | CPU Worker |

## 13. 确认节点注册

在 Mac 通过隧道查看公开节点列表：

```bash
curl --fail http://127.0.0.1:8443/api/v1/nodes
```

应能找到：

```json
{
  "identity": {
    "node_id": "mac-cpu-01"
  }
}
```

刚注册时：

```json
{
  "trust": {
    "status": "pending"
  }
}
```

Trust 审批需要在 Windows 上进行。Mac 不保存 Admin Token，也不执行管理员操作。

## 14. 等待 Windows 审批 Trust

Windows 操作者应：

1. 在 `/api/trust/nodes/mac-cpu-01` 获取当前 Trust 版本；
2. 使用 `mac-cpu-01` 的当前版本执行 approve；
3. 初始只允许 `public` / `internal`；
4. 等待 Mac 的下一次心跳。

Mac 侧检查：

```bash
curl --fail http://127.0.0.1:8443/api/v1/nodes
```

期望：

- `trust.status` 从 `pending` 变为 `trusted`；
- `runtime.status` 为 `online`；
- `runtime.last_heartbeat` 是当前时间附近。

Trusted 和 Online 必须同时满足，才可能被 Scheduler 选中。

## 15. 接收并执行远程任务

任务必须由 Windows 管理员通过 `POST /api/v1/tasks` 提交。Mac 不需要、也不能使用 Admin Token。

Windows 操作者提交 Classification 任务后，Mac Worker 会：

1. 通过隧道 Poll；
2. 接收 Offer；
3. 通过 Start Grant 获取任务；
4. 在本地执行 Classification Handler；
5. 把签名 Result 返回 Windows Controller。

Mac 侧观察 Worker Terminal 输出；正常情况下会看到注册、心跳、任务执行相关日志。

Mac 不需要手动调用任务 API。

## 16. 验收结果

在 Windows 侧完成并记录：

| 检查项 | 验收结果 |
|---|---|
| Mac Git Commit 与 Windows 一致 | PASS / FAIL |
| SSH 主机指纹核对 | PASS / FAIL |
| SSH 隧道 8443 建立 | PASS / FAIL |
| 通过隧道访问 `/health` | PASS / FAIL |
| 通过隧道访问 `/openapi.json` | PASS / FAIL |
| Mac 直接访问 Windows:8000 失败 | PASS / FAIL |
| `mac-cpu-01` 注册 | PASS / FAIL |
| Trust 审批 | PASS / FAIL |
| Runtime 在线 | PASS / FAIL |
| Classification 任务完成 | PASS / FAIL |
| 实际执行 Worker 是 `mac-cpu-01` | PASS / FAIL |
| Receipt 状态为 completed | PASS / FAIL |

只有完成任务执行、Attempt 校验和 Receipt 验收后，才算完成 Stage 5.2 的远程 CPU Worker 核心目标。

## 17. 安全清理

实验结束后，先停止提交新任务，等待当前任务结束。

在 Mac：

1. Terminal 2：Ctrl+C 停止 Worker；
2. Terminal 1：Ctrl+C 停止 SSH 隧道；
3. 可选：退出虚拟环境：

```bash
deactivate
```

在 Windows 侧停止 Controller、SSH 服务和临时防火墙规则。

不要：

- 删除或提交 `.env.worker.lan`；
- 把 Worker Secret 发到聊天或 Git；
- 从 Mac 反向开放 Controller 或 SSH Server；
- 在 Mac 上运行 Windows PowerShell 部署脚本。

## 18. Mac 侧故障排查

| 问题 | 检查 |
|---|---|
| `Connection refused` | Windows sshd 是否运行、22 端口、SSH 防火墙规则 |
| `Connection timed out` | Windows 真实有线 IP、同网段、Windows 防火墙来源 IP |
| `Permission denied (publickey)` | 公钥是否在 `trtunnel` 的 `authorized_keys`、ACL、是否使用正确私钥 |
| `Host key verification failed` | 主机密钥变化；停止并重新核验指纹，不要直接删除 known_hosts 绕过 |
| 隧道建立但 `/health` 失败 | Controller 是否运行、是否监听 127.0.0.1:8000、`PermitOpen` |
| `Port forwarding failed` | Mac 8443 占用；用 `lsof -nP -iTCP:8443 -sTCP:LISTEN` 检查 |
| Worker 401 | `mac-cpu-01` 是否在 Windows 的 Node Secret 映射中、Secret 是否一致 |
| Worker 注册但不能执行 | Trust、Runtime、Recovery admission、capability、数据分类 |
| Worker 无法启动 | Python 版本、venv 路径、`pip check`、`.env.worker.lan` 权限和格式 |
| Python 依赖安装失败 | 记录 macOS 版本、芯片架构、Python 版本和完整错误；不要修改核心代码绕过 |
| Git 版本不一致 | 重新 `git rev-parse HEAD`，切换到 Windows 批准的完整 Commit |

## 19. Mac 最终检查清单

- [ ] macOS 版本、芯片架构、Python/Git 版本已记录
- [ ] 项目使用 Windows 批准的同一 Commit
- [ ] `.venv` 创建成功
- [ ] `requirements.txt` 安装成功
- [ ] `pip check` 通过
- [ ] SSH 密钥已生成，私钥未离开 Mac
- [ ] Windows 已配置 Mac 公钥
- [ ] SSH 主机指纹已核对
- [ ] Terminal 1 隧道 `8443 → Windows 8000` 正在运行
- [ ] 通过隧道访问 `/health` 和 `/openapi.json`
- [ ] 直接访问 Windows:8000 被拒绝
- [ ] `.env.worker.lan` 权限为 600 且被 Git 忽略
- [ ] Node ID 为 `mac-cpu-01`
- [ ] Worker Secret 与 Windows 映射一致
- [ ] CPU Worker 启动
- [ ] 节点注册成功
- [ ] Windows 已批准 Trust
- [ ] Runtime 在线
- [ ] 收到并完成远程 Classification 任务
- [ ] 任务 Receipt 的 Worker 为 `mac-cpu-01`
- [ ] 实验结束按安全流程停止 Worker 和隧道
