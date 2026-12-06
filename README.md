# TrustRoute AI

## Worker credentials

Give each Worker its own secret in `TRUSTROUTE_NODE_SECRETS`. If the process environment sets this variable, it replaces the `.env` mapping. The Controller reads the effective mapping at startup. To revoke or rotate a Worker credential, remove or replace its entry in the effective configuration and restart the Controller. A Worker receiving a replacement secret must update its local configuration before reconnecting. An administrator's node trust revocation controls execution authorization independently of the Worker credential.
