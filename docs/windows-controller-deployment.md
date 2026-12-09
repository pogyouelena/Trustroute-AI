# Windows 主电脑部署指南 — TrustRoute AI Stage 5.1 / 5.2

本文只覆盖 Windows 侧的软件、系统配置、Controller、SSH Server、Trust 审批和任务验收。硬件准备不在此文件。

## 1. 本机角色

Windows 主电脑负责：

- Controller（FastAPI/Uvicorn）
- SQLite 数据库
- 安全调度器
- 管理员 API
- OpenSSH Server
- 后续可选本地 GPU Worker

macOS 电脑只作为远程 CPU Worker，**不需要**在 Mac 上安装 Controller、SQLite 或 SSH Server。

```text
macOS CPU Worker
      │
      │ SSH 加密隧道
      ▼
Windows 127.0.0.1:8000
Controller + SQLite
```

Controller 只监听 `127.0.0.1:8000`。Mac 通过本地 `8443` 端口经 SSH 隧道访问。

## 2. 前置条件

- Windows 管理员权限（安装 OpenSSH Server、创建账户、修改防火墙需要）。
- 项目目录：`D:\TrustRoute-AI`
- Python 虚拟环境：`D:\TrustRoute-AI\.venv`
- Python 3.14.7
- PowerShell
- Git
- 已获得 Mac 的 SSH 公钥
- 已确认 Mac 的有线 IPv4 地址

## 3. Git 版本冻结

当前（部署前）状态：

```text
Branch: feature/controller-integration
HEAD:   c79b34da9f27548597201cd6025ebcbdc90e5043
```

部署前先确认工作树和提交状态：

```powershell
Set-Location D:\TrustRoute-AI
git status -sb
git --no-pager log --oneline -5
git rev-parse HEAD
```

Stage 5.1 的新增部署脚本和文档如果尚未提交，应先 review、提交并推送，再让 Mac 使用**同一个 Commit Hash**。不要直接让 Mac 使用另一个版本。

确认生产配置变量名称：

```powershell
git grep -n -E "TRUSTROUTE_DATABASE_URL|DATABASE_URL" -- backend/core/config.py .env.example
```

实际使用的是 **`DATABASE_URL`**，不是 `TRUSTROUTE_DATABASE_URL`。

## 4. 准备隔离测试环境

第一次跨设备验收不要直接写生产数据库。建议使用独立测试 SQLite、独立 Task Encryption Key、独立 Admin Token 和独立 Node Secret。

推荐在**专用 Windows PowerShell 窗口**设置进程环境变量；这样不修改现有 `.env`，关闭窗口后测试环境消失。

### 4.1 创建测试数据库目录

```powershell
Set-Location D:\TrustRoute-AI
New-Item -ItemType Directory -Force -Path .\data\lan-test | Out-Null
```

### 4.2 生成测试凭据

在同一个测试 PowerShell 窗口执行：

```powershell
$env:DATABASE_URL = "sqlite:///D:/TrustRoute-AI/data/lan-test/trustroute.db"

$env:TRUSTROUTE_TASK_ENCRYPTION_KEY = (
  .\.venv\Scripts\python.exe -c "import base64,secrets; print(base64.b64encode(secrets.token_bytes(32)).decode())"
)

$env:TRUSTROUTE_ADMIN_ID = "lan-test-admin"

$env:TRUSTROUTE_ADMIN_TOKEN = (
  .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))"
)

$MacSecret = (
  .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))"
)

$env:TRUSTROUTE_NODE_SECRETS = (@{
  "mac-cpu-01" = $MacSecret
} | ConvertTo-Json -Compress)
```

要求：

- `$MacSecret` 是 Mac Worker 的共享密钥，只能通过安全方式配置到 Mac；
- 不要把 `$MacSecret`、Task Encryption Key 或 Admin Token 发到聊天/文档/Git；
- 不要把 Windows `.env`、数据库或 Task Encryption Key 复制到 Mac；
- 如果已有生产 Controller 正在运行，停止它或使用不同端口/数据库，避免端口和数据库所有权冲突。

### 4.3 确认测试环境变量已生效（不打印值）

```powershell
@(
  "DATABASE_URL",
  "TRUSTROUTE_TASK_ENCRYPTION_KEY",
  "TRUSTROUTE_ADMIN_ID",
  "TRUSTROUTE_ADMIN_TOKEN",
  "TRUSTROUTE_NODE_SECRETS"
) | ForEach-Object {
  $present = -not [string]::IsNullOrWhiteSpace(
    (Get-Item "Env:$_" -ErrorAction SilentlyContinue).Value
  )
  "$_ = $present"
}
```

期望全部为 `True`。

## 5. 安装 Windows OpenSSH Server

以**管理员 PowerShell**运行。

### 5.1 查看安装状态

```powershell
Get-WindowsCapability -Online |
  Where-Object Name -like 'OpenSSH*'
```

预期初始可能为：

```text
OpenSSH.Client   Installed
OpenSSH.Server   NotPresent
```

### 5.2 安装 OpenSSH Server

```powershell
Add-WindowsCapability -Online `
  -Name OpenSSH.Server~~~~0.0.1.0
```

检查：

```powershell
Get-Service sshd
```

安装程序可能自动创建 `OpenSSH-Server-In-TCP` 防火墙规则。**先不要直接开放，也不要关闭 Windows 防火墙。**

### 5.3 检查并禁用默认宽泛 SSH 规则

```powershell
Get-NetFirewallRule -Name OpenSSH-Server-In-TCP `
  -ErrorAction SilentlyContinue

Disable-NetFirewallRule -Name OpenSSH-Server-In-TCP `
  -ErrorAction SilentlyContinue
```

如果其他 OpenSSH 入站规则存在，也要检查：

```powershell
Get-NetFirewallRule -Direction Inbound |
  Where-Object DisplayName -match 'OpenSSH' |
  Select-Object Name, DisplayName, Enabled
```

只保留后面为 Mac 有线 IP 创建的窄规则。

如果 sshd 被安装程序启动，先停止：

```powershell
Stop-Service sshd -ErrorAction SilentlyContinue
```

## 6. 创建专用 SSH 用户

不要使用 Windows 管理员账户直接做隧道账户。

在管理员 PowerShell：

```powershell
$Password = Read-Host "设置 trtunnel 账户密码" -AsSecureString

New-LocalUser `
  -Name "trtunnel" `
  -Password $Password `
  -Description "TrustRoute AI SSH Tunnel"

Add-LocalGroupMember `
  -SID "S-1-5-32-545" `
  -Member "trtunnel"
```

要求：

- `trtunnel` 必须是普通用户；
- **不要**加入 Administrators；
- 如果已存在 `trtunnel`，先确认用途，不要覆盖。

## 7. 配置 Mac 公钥

在 Mac 上生成密钥后，把 **公钥**（`*.pub`）通过可信方式移到 Windows。不要传私钥。

### 7.1 首次登录 `trtunnel` 创建用户目录

在 Windows 注销当前账户，登录 `trtunnel` 一次，再回到原账户。

### 7.2 写入 authorized_keys

在 `trtunnel` 用户自己的普通 PowerShell 中执行：

```powershell
New-Item -ItemType Directory -Path "$HOME\.ssh" -Force

$PublicKey = Read-Host "粘贴 Mac 的完整 SSH 公钥"
Set-Content -Path "$HOME\.ssh\authorized_keys" `
  -Value $PublicKey -Encoding ascii
```

限制 ACL：

```powershell
$Account = "$env:USERDOMAIN\$env:USERNAME"

icacls "$HOME\.ssh\authorized_keys" `
  /inheritance:r `
  /grant:r "${Account}:F" "*S-1-5-18:F"
```

## 8. 配置 sshd 安全策略

在管理员 PowerShell 中生成/检查主机密钥：

```powershell
Start-Service sshd
Stop-Service sshd
```

备份配置：

```powershell
Copy-Item `
  "$env:ProgramData\ssh\sshd_config" `
  "$env:ProgramData\ssh\sshd_config.backup"
```

编辑：

```powershell
notepad "$env:ProgramData\ssh\sshd_config"
```

在第一个 `Match` 区块之前设置或修改以下全局项：

```text
Port 22
PubkeyAuthentication yes
PasswordAuthentication no
AllowUsers trtunnel
AllowTcpForwarding local
PermitOpen 127.0.0.1:8000
GatewayPorts no
AllowAgentForwarding no
PermitTTY no
MaxSessions 0
```

验证配置：

```powershell
& "$env:WINDIR\System32\OpenSSH\sshd.exe" -t
$LASTEXITCODE
```

预期为 `0`。如果配置不支持或语法错误，先修复；不要通过放宽安全限制绕过。

> `MaxSessions 0` 用于禁止普通登录会话，但保留端口转发能力。完成后应实际验证隧道能访问 `/health`。

## 9. 配置 Windows 防火墙

使用 Mac 的**真实有线 IPv4**，不要使用 Windows Wi-Fi 地址，也不要使用示例地址。

在管理员 PowerShell：

```powershell
$MacIP = "<MAC_WIRED_IP>"

New-NetFirewallRule `
  -Name "TrustRoute-LAN-SSH" `
  -DisplayName "TrustRoute LAN SSH from Mac" `
  -Direction Inbound `
  -Protocol TCP `
  -LocalPort 22 `
  -RemoteAddress $MacIP `
  -Action Allow `
  -Profile Private
```

检查：

```powershell
Get-NetFirewallRule -Name "TrustRoute-LAN-SSH"
Get-NetFirewallRule -Name "TrustRoute-LAN-SSH" |
  Get-NetFirewallAddressFilter
```

要求：

- 只允许 Mac 有线 IP；
- 不允许整个公网或整个 `/24`；
- 不开放 8000；
- 不关闭 Windows 防火墙；
- 如果实际网络配置文件不是 Private，按实际网络类型调整，但必须保持来源 IP 限制。

启动 SSH：

```powershell
Set-Service sshd -StartupType Manual
Start-Service sshd
Get-Service sshd
Get-NetTCPConnection -LocalPort 22 -State Listen
```

首次实验建议手动启动，不要设置开机自动启动。

## 10. 获取并核对 SSH 主机指纹

在 Windows 管理员 PowerShell：

```powershell
ssh-keygen -lf `
  "$env:ProgramData\ssh\ssh_host_ed25519_key.pub"
```

把 SHA256 指纹通过可信方式给 Mac 操作者。Mac 第一次连接时必须核对一致，再输入 `yes`。

## 11. 启动 Controller

在设置了测试环境变量的普通 PowerShell 窗口：

```powershell
Set-Location D:\TrustRoute-AI

.\.venv\Scripts\python.exe -m uvicorn backend.main:app `
  --host 127.0.0.1 `
  --port 8000
```

保持该窗口运行。

### 检查 Controller

另开一个 PowerShell：

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-WebRequest http://127.0.0.1:8000/docs -UseBasicParsing
Invoke-WebRequest http://127.0.0.1:8000/openapi.json -UseBasicParsing

Get-NetTCPConnection -LocalPort 8000 -State Listen
```

预期监听地址是：

```text
127.0.0.1:8000
```

不能是：

```text
0.0.0.0:8000
```

如果需要先检查配置：

```powershell
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\check_lan_prerequisites.ps1 -Port 8000
```

## 12. 等待 Mac 建立 SSH 隧道

Windows 侧不需要额外开放 Controller 端口。Mac 建立：

```bash
ssh -N -L 8443:127.0.0.1:8000 trtunnel@<WINDOWS_WIRED_IP>
```

Windows 侧应确认：

- 22 端口只监听允许的地址；
- 8000 只监听 `127.0.0.1`；
- Mac 直接访问 `<WINDOWS_WIRED_IP>:8000` 应失败；
- Mac 通过 `http://127.0.0.1:8443/health` 应成功。

Mac 侧检查命令见 macOS 文档。

## 13. 确认 Mac Worker 注册

Mac Worker 启动后，在 Windows 查询节点（节点列表是公开接口）：

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/v1/nodes |
  Select-Object -ExpandProperty identity
```

应能看到：

```text
node_id: mac-cpu-01
```

刚注册时 Trust 应为：

```text
pending
```

查询 Runtime：

```powershell
$nodes = Invoke-RestMethod http://127.0.0.1:8000/api/v1/nodes
$mac = $nodes | Where-Object { $_.identity.node_id -eq "mac-cpu-01" }
$mac.trust
$mac.runtime
```

## 14. 批准 Mac Worker 的 Trust

使用测试 Admin Token。

```powershell
$headers = @{
  Authorization = "Bearer $env:TRUSTROUTE_ADMIN_TOKEN"
}

$trust = Invoke-RestMethod -Headers $headers `
  -Uri "http://127.0.0.1:8000/api/trust/nodes/mac-cpu-01"

$trust
```

记录当前 `version`，首次通常为 `0`。

先只批准低敏感度数据，例如 `public` 和 `internal`：

```powershell
$body = @{
  expected_version = 0
  allowed_data_classes = @("public", "internal")
  expires_at = (Get-Date).ToUniversalTime().AddHours(2).ToString("o")
  reason = "lan_cpu_worker_verification"
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Headers $headers `
  -ContentType "application/json" `
  -Uri "http://127.0.0.1:8000/api/trust/nodes/mac-cpu-01/approve" `
  -Body $body
```

不要为了方便直接批准所有敏感级别。

批准后等待 Mac 的下一次心跳：

```powershell
Start-Sleep -Seconds 6

$nodes = Invoke-RestMethod http://127.0.0.1:8000/api/v1/nodes
$mac = $nodes | Where-Object { $_.identity.node_id -eq "mac-cpu-01" }
$mac.trust
$mac.runtime
```

期望：

- Trust：`trusted`
- Runtime：`online`
- `last_heartbeat` 是当前时间附近
- Recovery admission 没有隔离该节点

Trusted 和 Online 是两个不同状态，二者都满足才可能被调度。

## 15. 执行第一次真实跨设备任务

先确认：

- **Windows 本地 GPU Worker 没有启动**
- 只有 Mac CPU Worker 在运行
- Mac Trust 已批准
- Mac Runtime 在线

提交公开合成数据分类任务：

```powershell
$headers = @{
  Authorization = "Bearer $env:TRUSTROUTE_ADMIN_TOKEN"
}

$body = @{
  task_type = "classification"
  data_class = "public"
  priority = 5
  payload = @{
    schema_version = 1
    text = "The LAN deployment is excellent and reliable."
  }
} | ConvertTo-Json -Depth 6

$task = Invoke-RestMethod -Method Post -Headers $headers `
  -ContentType "application/json" `
  -Uri "http://127.0.0.1:8000/api/v1/tasks" `
  -Body $body

$task
$taskId = $task.task_id
```

轮询状态：

```powershell
for ($i = 0; $i -lt 60; $i++) {
  $status = Invoke-RestMethod -Headers $headers `
    -Uri "http://127.0.0.1:8000/api/v1/tasks/$taskId"
  $status.status
  if ($status.status -in @("completed", "failed", "cancelled", "rejected")) {
    break
  }
  Start-Sleep -Seconds 1
}

$status
```

成功时：

- `status = completed`
- `selected_node_id = mac-cpu-01`
- Attempt 的 `worker_id = mac-cpu-01`

查询结果和 Receipt：

```powershell
Invoke-RestMethod -Headers $headers `
  -Uri "http://127.0.0.1:8000/api/v1/tasks/$taskId/result"

Invoke-RestMethod -Headers $headers `
  -Uri "http://127.0.0.1:8000/api/v1/tasks/$taskId/attempt"
```

验收条件：

- 任务 COMPLETED；
- Attempt 是当前 Controller Epoch；
- Receipt 的 `worker_id = mac-cpu-01`；
- Receipt status 为 `completed`；
- result digest 与 Receipt 一致；
- 不出现 Windows 本地 Worker 抢占。

## 16. Stage 5.1 / 5.2 验收记录

完成真实双机后填写：

| 检查项 | 实际值 |
|---|---|
| Windows Git Commit | __________ |
| Windows 有线 IP | __________ |
| Mac 有线 IP | __________ |
| SSH 主机指纹 | __________ |
| Mac 隧道 `/health` | PASS / FAIL |
| Controller 仅监听 127.0.0.1:8000 | PASS / FAIL |
| Mac 直接访问 Windows:8000 被拒绝 | PASS / FAIL |
| mac-cpu-01 注册 | PASS / FAIL |
| Trust 审批 | PASS / FAIL |
| Runtime 在线 | PASS / FAIL |
| 分类任务完成 | PASS / FAIL |
| Attempt Worker | mac-cpu-01 |
| Receipt 状态 | completed |
| 任务 ID | __________ |

只有以上项目全部通过，才算完成 Stage 5.2 的远程 CPU Worker 核心验收。

## 17. 实验结束安全清理

先停止任务提交，等待当前任务完成。

在 Mac 上：

1. Ctrl+C 停止 Worker；
2. Ctrl+C 停止 SSH 隧道。

在 Windows 上：

1. Ctrl+C 停止 Controller；
2. 如需关闭 SSH 实验：

```powershell
Stop-Service sshd
Disable-NetFirewallRule -Name "TrustRoute-LAN-SSH" -ErrorAction SilentlyContinue
```

不要删除 OpenSSH 安装，也不要关闭 Windows 防火墙。

不要删除 `<database>.controller.lock` 来绕过正在运行的 Controller；正常停止进程即可。

## 18. Windows 侧故障排查

| 问题 | 检查 |
|---|---|
| SSH Connection refused | `Get-Service sshd`、22 端口监听、服务是否手动启动 |
| SSH timeout | 防火墙来源 IP、Mac 实际有线 IP、是否同一子网 |
| Permission denied (publickey) | `trtunnel` 用户、`authorized_keys` 路径、ACL、公钥是否完整 |
| 隧道建立但 `/health` 失败 | Controller 是否运行、是否监听 127.0.0.1:8000、`PermitOpen` |
| `Port forwarding failed` | sshd `AllowTcpForwarding local`、Mac 8443 是否占用 |
| Mac Worker 401 | Node ID 是否 `mac-cpu-01`、Controller Node Secret 映射、Worker Secret 是否一致 |
| Worker 注册但无法调度 | Trust、Runtime、Recovery admission、capability、数据类别 |
| 任务未被 Mac 领取 | Windows 本地 Worker 是否仍在运行；Mac Trust/Runtime 是否满足 |
| Task 长时间 queued | `/health` 的 `execution_state`、`queue_waiting_reason`、Mac 心跳 |
| Controller 启动失败 | 是否已有 Controller 占用同一数据库；不要删除 lock 文件绕过 |
| 数据库打开失败 | 测试 DB 路径是否正确、目录是否可写、是否使用了网络共享盘 |

## 19. 最终检查清单

- [ ] Windows Stage 5.1 改动已提交/推送，Mac 使用相同 Commit
- [ ] OpenSSH Server 已安装
- [ ] `trtunnel` 是普通用户，密码登录已禁用
- [ ] Mac 公钥已写入，ACL 已限制
- [ ] sshd 配置通过 `sshd -t`
- [ ] 防火墙只允许 Mac 有线 IP 访问 22
- [ ] 默认宽泛 OpenSSH 规则已禁用
- [ ] Controller 使用隔离测试数据库
- [ ] Controller 只监听 `127.0.0.1:8000`
- [ ] `/health`、`/docs`、`/openapi.json` 正常
- [ ] Mac SSH 隧道 `/health` 成功
- [ ] Mac 直接访问 Windows:8000 失败
- [ ] `mac-cpu-01` 已注册
- [ ] Trust 已批准
- [ ] Runtime 在线
- [ ] CPU Classification 任务完成
- [ ] Attempt/Receipt 的 worker 为 `mac-cpu-01`
- [ ] 实验结束按安全流程停止服务
