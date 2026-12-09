# TrustRoute AI — Secure LAN Deployment (Stage 5.1)

## 1. Scope and verification status

Stage 5.1 prepares a secure two-host LAN deployment **foundation**. It reuses the
existing Controller and Worker implementations; it does not add a network
protocol, scheduler algorithm, database schema or distributed Controller.

| Capability | Status |
|---|---|
| Local loopback Controller + CPU Worker deployment | **Locally verified** (Stage 5.1 smoke) |
| Existing Worker remote-HTTP restriction / HTTPS validation | **Implemented and unit tested** |
| Deployment validation helpers and PowerShell wrappers | **Implemented and locally tested** |
| Two physical hosts on the LAN | **NOT VERIFIED** — no secondary host was provided/accessed |
| SSH tunnel or TLS reverse proxy on this host | **NOT VERIFIED** — SSH server/TLS proxy not installed; no system change made |
| Firewall rule installation | **Not performed** — requires operator approval |
| Physical remote Worker registration/heartbeat/execution | **NOT VERIFIED** |
| Stage 5.2 | **Not started** |

A localhost process is **not** a second physical device. The local smoke test
below is a deployment/regression check only; it is not physical LAN acceptance.

Role-specific operator handouts:

- [Windows Controller Deployment](windows-controller-deployment.md)
- [macOS CPU Worker Deployment](macos-cpu-worker-deployment.md)

## 2. Target topology

```text
Host A (primary, Windows)                         Host B (secondary CPU Worker)
┌──────────────────────────────────┐             ┌─────────────────────────────┐
│ Controller (Uvicorn/FastAPI)     │             │ CPU Worker process          │
│ bind 127.0.0.1:8000              │             │ existing scripts.run_worker │
│ SQLite schema v1 on local disk   │             │ unique Node ID + secret     │
│ Admin API                        │             │ loopback tunnel endpoint    │
│ Optional local GPU Worker        │             │                             │
└──────────────┬───────────────────┘             └──────────────┬──────────────┘
               │                                               │
               │  encrypted SSH tunnel (recommended)           │
               │  Host B local port 8443 → Host A 127.0.0.1:8000
               └───────────────────────────────────────────────┘

Alternative: Host A TLS reverse proxy 443 → 127.0.0.1:8000; Host B connects
with https://<controller-name>:443 using a trusted certificate.
```

Roles:

- **Host A** owns the Controller process, the local SQLite file, Controller
  ownership lock, admin credentials, task encryption key, Node-secret map and
  optional local GPU Worker.
- **Host B** owns one remote CPU Worker identity/secret and its own Python
  environment. It has no database, admin token or Controller private key.
- Workers make outbound connections to the Controller. Do not open a Controller
  execution listener to the public internet.

## 3. Primary-host diagnostics observed in this environment

Read-only discovery was performed; no network or firewall configuration was
changed.

| Item | Observed value |
|---|---|
| Active LAN interface | `WLAN` — Killer Wi-Fi 6E AX1675i, LinkSpeed 865 Mbps |
| IPv4 address | `192.168.2.21/24` (DHCP) |
| Default gateway | `192.168.2.1` via WLAN |
| Candidate LAN subnet | `192.168.2.0/24` |
| Ethernet | Realtek PCIe GbE, **disconnected**, APIPA `169.254.161.40/16` |
| Bluetooth PAN | disconnected/link-local; not a LAN candidate |
| Wi-Fi Direct virtual adapters | link-local only (`169.254.x.x`); not LAN candidates |
| Loopback | `127.0.0.1/8`; Controller/Worker smoke only |
| Active VPN/VM/container adapter | none detected in this diagnostic |
| Project virtual environment | `D:\TrustRoute-AI\.venv`, Python 3.14.7 |
| CUDA interpreter | `D:\Coding\python.exe`, Python 3.14.7 |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB, driver 617.71 |
| Torch | 2.11.0+cu128; CUDA available, one device |
| Proposed Controller port | 8000; **no listener** on 8000 |
| Windows Firewall | Domain/Private/Public enabled; inbound default `NotConfigured` |
| SSH client | `C:\Windows\System32\OpenSSH\ssh.exe` present |
| SSH server (`sshd`) | **not installed** |
| TLS reverse proxy | Caddy/nginx not installed; OpenSSL CLI not found |

The WLAN address is DHCP-assigned. Re-run discovery before deployment; use a DHCP
reservation if the address must remain stable. Do not assume this address belongs
to another machine or that Host B is reachable.

### LAN discovery commands

```powershell
Get-NetAdapter |
  Select-Object Name, InterfaceDescription, Status, LinkSpeed, ifIndex

Get-NetIPAddress -AddressFamily IPv4 |
  Select-Object InterfaceAlias, InterfaceIndex, IPAddress, PrefixLength, PrefixOrigin

Get-NetRoute -AddressFamily IPv4 -DestinationPrefix "0.0.0.0/0" |
  Select-Object InterfaceAlias, NextHop, RouteMetric

Get-NetTCPConnection -State Listen -LocalPort 8000 -ErrorAction SilentlyContinue
Get-NetFirewallProfile |
  Select-Object Name, Enabled, DefaultInboundAction, DefaultOutboundAction
```

Classify addresses:

- `127.0.0.0/8` = loopback only.
- `169.254.0.0/16` = APIPA/link-local; not usable LAN addressing.
- VPN/Hyper-V/WSL/container adapters must not be selected merely because they
  have addresses.
- Use the physical adapter with the default route and the intended LAN subnet.
- Do not scan unrelated hosts or subnets. Confirm Host B with the operator.

## 4. Existing remote Worker support

The existing Worker transport already enforces:

- `http://` only for loopback hosts (`127.0.0.1`, `localhost`, `::1`);
- remote Controller URLs require `https://`;
- certificate and hostname verification stay enabled;
- no redirects;
- bounded response bodies and connect/read timeouts;
- the existing one-time challenge/HMAC/nonce protocol is unchanged.

The Controller does not terminate TLS itself in this deployment. It must sit
behind a TLS reverse proxy, or receive traffic through an encrypted tunnel whose
local endpoint is loopback. HMAC authentication is not transport encryption.

## 5. Chosen secure transport

### Recommended Stage 5.1 approach: SSH local port forwarding

Keep the Controller bound to `127.0.0.1:8000` on Host A. On Host B, create an SSH
local forward:

```powershell
ssh -N -L 8443:127.0.0.1:8000 <HOST_A_SSH_USER>@<HOST_A_LAN_IP>
```

Then configure the Worker with:

```text
WORKER_CONTROLLER_URL=http://127.0.0.1:8443
```

Why this is the smallest compatible approach:

- LAN traffic is encrypted and authenticated by SSH between Host B and Host A.
- The existing Worker sees only a loopback HTTP endpoint, which its transport
  permits; no remote-HTTP bypass or TLS-verification weakening is introduced.
- The Controller port is never exposed to the LAN.
- The HMAC, nonce, administrator-authentication and API contracts are unchanged.
- No local CA certificate, reverse-proxy service or host trust-store modification
  is required.
- Only the SSH service port must be reachable from Host B.

Prerequisites/operator actions:

1. Install/enable an SSH server on Host A (currently absent). This requires
   operator approval and an elevated installation; it was not performed.
2. Approve a firewall allow rule only for the SSH port from Host B's exact LAN
   address (or a tightly scoped subnet), Private/Domain profile as appropriate.
3. Verify the SSH host-key fingerprint out of band before accepting it in Host
   B's `known_hosts`. Do not trust an unverified `ssh-keyscan` result.
4. Use an account/key limited to the needed access; do not share the admin token
   with Host B.
5. Ensure Host B's SSH client and network path work. Keep the tunnel process
   running while the Worker executes.

Host A's existing SSH client does not provide an SSH server; no SSH daemon was
installed or started for this stage.

### Alternative: TLS reverse proxy

Use this when Host A can run an approved TLS reverse proxy (e.g. an existing
organization-standard proxy) and certificate distribution/trust changes are
permitted.

- Reverse proxy listens on a LAN interface/port, terminates TLS, forwards to
  `127.0.0.1:8000`; do not expose the backend Controller port directly.
- Certificate SAN must match the Host B Worker URL hostname exactly; keep
  certificate/hostname verification enabled.
- Host B must trust the issuing CA/root. Importing a local CA into the Windows
  trust store requires explicit operator approval and was not performed.
- Private keys stay only on Host A with restricted ACLs; never commit
  certificates containing private key material.
- Firewall allowlist only the reverse-proxy port from Host B (or approved
  Worker subnet); no public internet exposure.

Stage 5.1 does not commit TLS private keys/certificates and does not install a
reverse proxy.

## 6. Firewall and TLS prerequisites

The Windows firewall is currently enabled on all profiles. No rules were
created, changed or removed.

| Transport | Host A inbound allowlist | Host B requirement | Controller exposure |
|---|---|---|---|
| SSH tunnel (recommended) | TCP SSH port (normally 22), only from Host B's LAN IP | SSH client; outbound LAN access to Host A SSH port | None; Controller on loopback |
| TLS reverse proxy | TCP 443 (or approved port), only from Host B/subnet | Trusted certificate for Controller hostname | None; proxy listens, backend loopback |

Do **not**:

- disable Windows Firewall;
- expose Controller port 8000 publicly or to the whole LAN;
- open all ports or whole `/24` unless the operator explicitly approves;
- disable certificate/hostname verification;
- use plain HTTP to a non-loopback Controller URL;
- send Worker secrets over unencrypted chat/email or store them in Git.

If a rule is required, the operator must approve and create it separately, for
example (do not run without approval):

```powershell
# EXAMPLE ONLY — requires operator approval and a real Host B address.
New-NetFirewallRule -DisplayName "TrustRoute SSH tunnel from Host B" `
  -Direction Inbound -Protocol TCP -LocalPort 22 `
  -RemoteAddress <HOST_B_LAN_IP> -Action Allow -Profile Private
```

For TLS reverse proxy, replace port 22 with the approved TLS port and restrict
RemoteAddress similarly. No firewall rule was run in this stage.

## 7. Controller-only configuration

Place these in the Host A project `.env` (or the process environment). Never
commit the real file.

```text
# Host A - Controller-only configuration (placeholders)
DATABASE_URL=sqlite:///D:/TrustRoute-AI/data/trustroute.db
TRUSTROUTE_TASK_ENCRYPTION_KEY=<BASE64_32_BYTE_KEY>
TRUSTROUTE_NODE_SECRETS={"lan-cpu-worker":"<64_LOWERCASE_HEX_SECRET>","local-gpu-01":"<DIFFERENT_64_HEX_SECRET>"}
TRUSTROUTE_ADMIN_ID=lan-admin
TRUSTROUTE_ADMIN_TOKEN=<AT_LEAST_32_CHARACTER_RANDOM_TOKEN>
```

Rules:

- SQLite file must be on local disk, never a shared network filesystem.
- Exactly one Controller may own the database.
- `TRUSTROUTE_TASK_ENCRYPTION_KEY` must stay stable across restarts; losing it
  makes persisted Task payloads/results unrecoverable.
- Each Worker Node ID has a **unique** 64-lowercase-hex secret. Secrets must
  differ from the admin token.
- The admin token is never placed on Host B or in Worker task payloads.
- `.env` and `.env.*` are Git-ignored except tracked examples.

Generate placeholders locally; do not paste real output into documentation:

```powershell
python -c "import base64, secrets; print(base64.b64encode(secrets.token_bytes(32)).decode())"
python -c "import secrets; print(secrets.token_hex(32))"
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

## 8. Worker-only configuration

On Host B, copy the existing CPU example and edit it:

```powershell
Copy-Item .env.worker.cpu.example .env.worker.lan
```

```text
# Host B - CPU Worker only (placeholders)
WORKER_NODE_ID=lan-cpu-worker
WORKER_NODE_NAME=Secondary LAN CPU Worker
WORKER_NODE_TYPE=edge_worker
WORKER_CONTROLLER_URL=http://127.0.0.1:8443
WORKER_ENDPOINT=http://<HOST_B_LAN_IP>:9101
WORKER_NODE_SECRET=<SAME_64_HEX_SECRET_AS_HOST_A_MAPPING>
WORKER_GPU_INDEX=0
WORKER_HEARTBEAT_INTERVAL=5
WORKER_HTTP_TIMEOUT=10
```

- `WORKER_CONTROLLER_URL` is loopback **only because** the SSH tunnel exists.
  Without a tunnel, a remote Worker URL must be `https://...`.
- `WORKER_NODE_SECRET` is the only secret in this file. Protect the file with
  appropriate Windows ACLs; do not commit it.
- `WORKER_ENDPOINT` is identity metadata; the Controller does not connect to it.
- Do not put Controller admin credentials, task keys, TLS private keys or provider
  API keys in a CPU Worker file.

Existing GPU/Cloud profiles remain available; they are not changed by Stage 5.1.

## 9. Deployment scripts

New lightweight PowerShell wrappers call the existing runtime; they do not
replace or duplicate `scripts/run_worker.py`:

| Script | Purpose |
|---|---|
| `scripts/check_lan_prerequisites.ps1` | Read-only LAN address/port/firewall/SSH/config checks |
| `scripts/start_controller.ps1` | Validate Controller config, enforce loopback bind, start existing Uvicorn app |
| `scripts/start_worker.ps1` | Validate Worker env/transport, start existing Worker profile |
| `scripts/check_lan_connectivity.ps1` | Check `/health` and `/openapi.json` over HTTP(S) |
| `scripts/lan_deployment.py` | Shared validation/health logic and CLI used by wrappers |

Safety behavior:

- Missing/invalid configuration exits nonzero (validation failures exit 2).
- No secret values are printed.
- The Controller wrapper rejects non-loopback bind addresses; it does not set up
  TLS or firewall rules automatically.
- The Worker wrapper validates the existing HTTPS/loopback transport rule and
  then invokes the existing `scripts.run_worker`.
- No firewall, TLS, trust-store or network changes are performed.

## 10. Exact Controller startup (Host A)

From `D:\TrustRoute-AI`:

```powershell
# 1. Read-only prerequisites/configuration check
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\check_lan_prerequisites.ps1 -Port 8000

# 2. Start Controller (loopback only; run in a dedicated terminal)
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\start_controller.ps1 -Port 8000
```

Equivalent direct command used by the wrapper:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app `
  --host 127.0.0.1 --port 8000
```

Verify locally:

```powershell
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\check_lan_connectivity.ps1 `
  -ControllerUrl http://127.0.0.1:8000
```

Start the optional local GPU Worker with the existing GPU profile and CUDA
interpreter (as supported in Stage 4):

```powershell
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\start_worker.ps1 -Profile gpu `
  -WorkerEnvFile .env.worker.gpu `
  -Python D:\Coding\python.exe
```

Do not change the Controller to `0.0.0.0` for this approach.

## 11. Secondary CPU Worker setup (Host B)

The following assumes an approved Host A LAN address and an approved SSH-tunnel
prerequisite. Do not treat these as completed until Host B actually runs them.

1. **Supported OS/Python**: the tested deployment target is Windows 11 x64 with
   Python 3.14.7. Windows 10, Linux and other operating systems have not been
   physically verified in this project; do not claim them without testing.
2. **Obtain approved project version**: clone/copy the approved repository
   revision from your internal source (do not invent a public URL):
   ```powershell
   git clone <APPROVED_REPOSITORY_URL> D:\TrustRoute-AI
   Set-Location D:\TrustRoute-AI
   git checkout <APPROVED_COMMIT>
   ```
   Use the reviewed release/commit approved by the operator; do not rely on an
   unapproved fork.
3. **Create venv and install CPU dependencies**:
   ```powershell
   py -3.14 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
4. **Configure unique Worker identity**:
   ```powershell
   Copy-Item .env.worker.cpu.example .env.worker.lan
   notepad .env.worker.lan
   ```
   Set `WORKER_NODE_ID`, name, type `edge_worker`, endpoint and the URL from the
   next step.
5. **Install the shared secret securely**: obtain the unique 64-lowercase-hex
   secret from the operator's secret store; place it only in
   `WORKER_NODE_SECRET`; restrict file ACLs; do not commit it.
6. **Configure Controller URL** for the tunnel: `http://127.0.0.1:8443`. If using
   an approved TLS reverse proxy instead, use its exact `https://` hostname.
7. **Establish transport trust**:
   - SSH tunnel: verify Host A's SSH host-key fingerprint out of band first.
   - TLS proxy: install/trust the approved CA certificate on Host B (operator
     approval required); rely on hostname verification.
8. **Start the SSH tunnel** on Host B before the Worker:
   ```powershell
   ssh -N -L 8443:127.0.0.1:8000 <HOST_A_SSH_USER>@<HOST_A_LAN_IP>
   ```
   Keep this terminal open. Do not use an unverified SSH host key.
9. **Verify tunnel connectivity**:
   ```powershell
   .\.venv\Scripts\python.exe -m scripts.lan_deployment health `
     --url http://127.0.0.1:8443
   ```
   Expected: `ok: true`, `health_status: 200`, `openapi_status: 200`.
10. **Validate Worker config** without starting:
    ```powershell
    powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass `
      -File .\scripts\start_worker.ps1 -Profile cpu `
      -WorkerEnvFile .env.worker.lan -CheckOnly
    ```
11. **Start Worker** in a dedicated terminal:
    ```powershell
    powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass `
      -File .\scripts\start_worker.ps1 -Profile cpu `
      -WorkerEnvFile .env.worker.lan
    ```
12. **Verify registration** on Host A:
    ```powershell
    Invoke-RestMethod http://127.0.0.1:8000/api/v1/nodes |
      Select-Object -ExpandProperty identity
    ```
    The new Node ID should appear with Trust `pending` and Runtime status moving
    toward `online` after authenticated heartbeats.
13. **Approve Trust** on Host A using the admin token from the Host A secret
    environment (never copy it to Host B):
    ```powershell
    $headers = @{ Authorization = "Bearer $env:TRUSTROUTE_ADMIN_TOKEN" }
    $body = @{
      expected_version = 0
      allowed_data_classes = @("public", "internal")
      expires_at = (Get-Date).ToUniversalTime().AddHours(1).ToString("o")
      reason = "lan_worker_verified"
    } | ConvertTo-Json
    Invoke-RestMethod -Method Post -Headers $headers `
      -ContentType "application/json" `
      -Uri "http://127.0.0.1:8000/api/trust/nodes/<LAN_CPU_WORKER_ID>/approve" `
      -Body $body
    ```
14. **Verify fresh heartbeat/online Runtime**:
    ```powershell
    (Invoke-RestMethod http://127.0.0.1:8000/api/v1/nodes |
      Where-Object { $_.identity.node_id -eq "<LAN_CPU_WORKER_ID>" }).runtime |
      Select-Object status, last_heartbeat
    ```
    Trust approval alone is insufficient; Runtime must be online/eligible.
15. **Submit a deterministic CPU-compatible Task**:
    ```powershell
    $headers = @{ Authorization = "Bearer $env:TRUSTROUTE_ADMIN_TOKEN" }
    $task = Invoke-RestMethod -Method Post -Headers $headers `
      -ContentType "application/json" `
      -Uri "http://127.0.0.1:8000/api/v1/tasks" `
      -Body (@{
        task_type = "classification"
        data_class = "internal"
        payload = @{ schema_version = 1; text = "The LAN service is excellent." }
      } | ConvertTo-Json -Depth 6)
    $task.task_id
    ```
16. **Retrieve result and Receipt**:
    ```powershell
    Invoke-RestMethod -Headers $headers `
      -Uri "http://127.0.0.1:8000/api/v1/tasks/<TASK_ID>/result"
    Invoke-RestMethod -Headers $headers `
      -Uri "http://127.0.0.1:8000/api/v1/tasks/<TASK_ID>/attempt"
    ```

## 12. Connectivity and security verification checklist

On Host A:

- [ ] `check_lan_prerequisites.ps1` reports valid Controller config and free port.
- [ ] Controller starts loopback only; `/health` and `/openapi.json` respond.
- [ ] Admin APIs require the admin Bearer token.
- [ ] Worker Node appears after authenticated registration.
- [ ] Runtime heartbeat is fresh; Trust approval was required for execution.
- [ ] Recovery status/admission is understood after any restart.
- [ ] No public/internet exposure; firewall profiles remain enabled.
- [ ] SQLite is on local disk; only one Controller owns it.

On Host B:

- [ ] Approved project/commit and Python 3.14.7 environment installed.
- [ ] Worker env contains only Worker-only config; secret protected.
- [ ] SSH tunnel is up with verified host key, or TLS reverse proxy certificate
      is trusted and hostname matches.
- [ ] `lan_deployment health` returns `ok: true`.
- [ ] Worker starts with the CPU profile; no handler fallback is assumed.
- [ ] Node ID/secret exactly match Host A's mapping.

Do not declare physical LAN success until all of the above has been observed on
the actual second machine.

## 13. Stage 5.1 local verification evidence

Performed on the primary host only, using temporary SQLite, temporary
credentials, temporary keys and isolated loopback ports:

- Controller startup via real Uvicorn/FastAPI lifespan: PASS.
- `/health` returned `execution_state: available`.
- `/docs` and `/openapi.json` available; 24 OpenAPI paths.
- SQLite schema v1; one Controller epoch.
- CPU Worker started via existing `scripts.run_worker`; registered as pending.
- Admin Trust approval and authenticated heartbeat: Runtime online.
- Deterministic CPU classification Task completed.
- Selected Worker, Attempt and Receipt persisted; receipt digest matched.
- Persisted counts: controller_state 1, nodes 1, tasks 1, attempts 1, receipts 1,
  queue_entries 0, audit_events 3.
- Audit actions included `auth.admin_success`, `trust.approve`,
  `recovery.complete`.
- Encrypted request/result did not contain plaintext payload marker.
- Controller shutdown via `CTRL_BREAK_EVENT` (Windows signal exit code 3) wrote
  Uvicorn's normal `Application shutdown complete`; restart succeeded from the
  same database and released/reacquired ownership.
- Restart preserved Task/Attempt/Receipt/audit history and rotated the Controller
  epoch exactly once while preserving the previous epoch.
- New recovery-complete audit event appended (4 audit events total).
- PowerShell wrappers:
  - valid check-only Controller config: exit 0;
  - valid check-only Worker config: exit 0;
  - no secret values appeared in wrapper output;
  - invalid config: exit 2 and no service started;
  - connectivity failure: exit 1.
- New helper tests: **11 passed** (`tests/test_lan_deployment.py`).
- Focused relevant regression: **412 passed, 1 warning** across configuration,
  identity, admin auth, Worker agent/HTTP/E2E/loop/client/challenge, heartbeat,
  Controller execution integration and LAN helper tests.
- The full Stage 4 CPU campaign was not repeated because this stage changed only
  deployment scripts/helpers, documentation and focused tests; no production
  Controller/Worker core behavior was modified.

This is a **local loopback** verification. It does not prove two-host LAN
connectivity, SSH/TLS transport, Host B Python installation, Host B firewall
state, remote heartbeats or physical device execution.

## 14. Actual blockers requiring operator action

1. **No secondary physical host was provided or accessed.** Cannot register,
   heartbeat or execute on Host B from this session.
2. **Host A has no SSH server installed.** The recommended SSH tunnel needs an
   operator-approved OpenSSH Server installation/service/host-key setup before
   Host B can connect. It was not installed.
3. **No TLS reverse proxy is installed.** The alternative requires approved
   software/service installation, certificate lifecycle and Host B trust-store
   changes; none were performed.
4. **No firewall rule was approved or created.** Windows Firewall remains
   enabled; the required SSH/TLS allowlist rule must be approved and created by
   the operator for the exact Host B address/subnet.
5. **No secondary-host credentials or approved commit were supplied.** The
   operator must provide an approved project revision, unique Worker identity and
   secret through a secure channel.
6. **No certificate/private-key material was generated or committed.** If the
   TLS alternative is selected, the operator must provide certificate trust
   material and hostname/SAN alignment.

## 15. Troubleshooting

| Symptom | Action |
|---|---|
| PowerShell exits 2 before startup | Read validation errors; missing `DATABASE_URL`/task key/admin/Node secrets, invalid Worker file or invalid transport URL. No service was started. |
| Worker rejects Controller URL | Remote plain HTTP is intentionally rejected; use HTTPS or the loopback SSH tunnel URL. Do not bypass the check. |
| Worker cannot register / 401 | Check Node ID exists in `TRUSTROUTE_NODE_SECRETS`, secret matches, Controller/tunnel restarted, nonce not stale. |
| Trust pending / Runtime offline | Approve Trust with current version; allow a fresh heartbeat; verify no recovery drain isolation. |
| `connection refused` from Host B | Tunnel not running, wrong local port, SSH server absent, firewall blocks SSH, or Controller is not running on 127.0.0.1:8000. |
| SSH host-key warning | Stop; verify Host A fingerprint out of band; do not blindly accept. |
| TLS certificate error | Ensure Host B trusts the CA, URL hostname matches SAN, and TLS verification was not disabled. |
| Port 8000 in use | Identify the listener; do not kill unrelated processes. Choose an approved port or stop the old Controller safely. |
| Recovery admission isolation | Use admin recovery status; confirm drained computation only after operator verification; a new heartbeat follows. |
| GPU Worker exits | Verify CUDA Python/torch/driver/model and `WORKER_NODE_TYPE=local_gpu`; no CPU fallback. |
| Cloud LLM Worker exits | Verify real provider `TRUSTROUTE_LLM_*` configuration only when approved; Stage 5.1 makes no provider call. |

## 16. Safe shutdown

1. Stop Host B CPU Worker with Ctrl+C in its terminal.
2. Stop the SSH tunnel (Ctrl+C) or TLS proxy only after Worker exit.
3. Stop Host A Controller with Ctrl+C; wait for Uvicorn's
   `Application shutdown complete`.
4. Confirm no Controller/Worker process remains if restarting; do not delete
   `<database>.controller.lock` to bypass a live owner.
5. Restart with the same database, task key, Node secrets and admin config.

## 17. Deployment checklist (operator)

- [ ] Approve topology/addresses; identify Host A PHY LAN IP and subnet.
- [ ] Confirm Host B exists, is powered/networked and is under operator control.
- [ ] Choose transport: SSH tunnel (recommended) or approved TLS reverse proxy.
- [ ] Complete TLS/SSH prerequisites and certificate/tunnel trust before starting.
- [ ] Approve and create only the required firewall allowlist rule.
- [ ] Deploy Controller locally with SQLite on local disk and protected secrets.
- [ ] Start Controller loopback and verify health/OpenAPI.
- [ ] Deploy CPU Worker venv/dependencies on Host B.
- [ ] Configure unique Worker identity/secret and loopback tunnel URL.
- [ ] Start tunnel; verify health through it.
- [ ] Start Worker; verify registration and fresh heartbeat.
- [ ] Approve Trust; verify Runtime online and policy eligibility.
- [ ] Submit deterministic CPU Task; verify result/Receipt/audit.
- [ ] Restart Controller/Worker and verify recovery history expectations.
- [ ] Record physical-host evidence; do not claim success before this.

Do not begin Stage 5.2 from this foundation until physical LAN acceptance is
approved and completed.
