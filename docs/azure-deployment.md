# Azure deployment plan

**Not deployed.** This is a plan. Nothing was created in Azure and
no costs were incurred. Check current service limits and prices in
the Azure pricing calculator before starting.

| Part | Service | Notes |
|---|---|---|
| API and MCP server | Container Apps | The MCP server stays inside the API container, over stdio |
| Interface | Container Apps | The only public part |
| Databases | Azure Database for PostgreSQL Flexible Server | Allow the `vector` extension |
| Language model | Azure OpenAI | Set `LLM_PROVIDER=azure`. Local Ollama is not suitable here |
| Secrets | Key Vault with a managed identity | Database URLs and `JWT_SECRET` |
| Images | Container Registry | Pushed by GitHub Actions with OIDC |
| Reports | Azure Files mounted at `/app/reports` | Container disks are temporary |
| Logs | Log Analytics | Already free of report content |

## Before going live

1. Replace the built-in accounts with Microsoft Entra ID.
2. Move sign-in and question limits to shared storage.
3. Put the API and databases on a private network with TLS.
4. Turn on point-in-time restore and test a restore.
5. Run the evaluation with the Azure model. Local results do not
   transfer to another model.
6. Set a budget alert and a spending limit.

The database is likely to be the largest fixed cost, and model
usage the largest variable one. A single small environment that is
stopped when unused keeps both low.
