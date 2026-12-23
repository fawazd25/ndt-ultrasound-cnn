data "azurerm_client_config" "moi" {}

resource "azurerm_resource_group" "projet" {
  name     = "rg-${var.prefixe}"
  location = var.region
}

resource "azurerm_log_analytics_workspace" "journaux" {
  name                = "log-${var.prefixe}"
  location            = azurerm_resource_group.projet.location
  resource_group_name = azurerm_resource_group.projet.name
  sku                 = "PerGB2018"
  retention_in_days   = 30
}

resource "azurerm_container_registry" "registre" {
  name                = "${var.prefixe}acr"
  location            = azurerm_resource_group.projet.location
  resource_group_name = azurerm_resource_group.projet.name
  sku                 = "Basic"
  admin_enabled       = false
}

resource "azurerm_user_assigned_identity" "app" {
  name                = "id-${var.prefixe}-app"
  location            = azurerm_resource_group.projet.location
  resource_group_name = azurerm_resource_group.projet.name
}

resource "azurerm_role_assignment" "app_acr_pull" {
  scope                = azurerm_container_registry.registre.id
  role_definition_name = "AcrPull"
  principal_id         = azurerm_user_assigned_identity.app.principal_id
}

resource "azurerm_key_vault" "coffre" {
  name                       = "kv-${var.prefixe}"
  location                   = azurerm_resource_group.projet.location
  resource_group_name        = azurerm_resource_group.projet.name
  tenant_id                  = data.azurerm_client_config.moi.tenant_id
  sku_name                   = "standard"
  rbac_authorization_enabled = true
  soft_delete_retention_days = 7
}

resource "azurerm_role_assignment" "moi_coffre" {
  scope                = azurerm_key_vault.coffre.id
  role_definition_name = "Key Vault Secrets Officer"
  principal_id         = data.azurerm_client_config.moi.object_id
}

resource "azurerm_role_assignment" "app_coffre" {
  scope                = azurerm_key_vault.coffre.id
  role_definition_name = "Key Vault Secrets User"
  principal_id         = azurerm_user_assigned_identity.app.principal_id
}

resource "random_password" "cle_api" {
  length  = 40
  special = false
}

resource "azurerm_key_vault_secret" "cle_api" {
  name         = "api-key"
  value        = random_password.cle_api.result
  key_vault_id = azurerm_key_vault.coffre.id
  depends_on   = [azurerm_role_assignment.moi_coffre]
}

resource "azurerm_container_app_environment" "env" {
  name                       = "cae-${var.prefixe}"
  location                   = azurerm_resource_group.projet.location
  resource_group_name        = azurerm_resource_group.projet.name
  logs_destination           = "log-analytics"
  log_analytics_workspace_id = azurerm_log_analytics_workspace.journaux.id

  workload_profile {
    name                  = "Consumption"
    workload_profile_type = "Consumption"
  }
}

# Azure crée l'environnement en mode express si la requête ne précise pas le mode,
# et azurerm 5.16 n'a pas d'argument pour le préciser. Or le mode express refuse
# les secrets qui pointent vers le Key Vault : on passe donc en mode standard.
resource "azapi_resource_action" "env_standard" {
  type        = "Microsoft.App/managedEnvironments@2026-07-01"
  resource_id = azurerm_container_app_environment.env.id
  method      = "PATCH"

  body = {
    properties = {
      environmentMode = "WorkloadProfiles"
    }
  }
}

resource "azurerm_container_app" "api" {
  name                         = "ca-${var.prefixe}"
  container_app_environment_id = azurerm_container_app_environment.env.id
  resource_group_name          = azurerm_resource_group.projet.name
  revision_mode                = "Single"
  workload_profile_name        = "Consumption"

  identity {
    type         = "UserAssigned"
    identity_ids = [azurerm_user_assigned_identity.app.id]
  }

  registry {
    server   = azurerm_container_registry.registre.login_server
    identity = azurerm_user_assigned_identity.app.id
  }

  secret {
    name                = "api-key"
    identity            = azurerm_user_assigned_identity.app.id
    key_vault_secret_id = azurerm_key_vault_secret.cle_api.versionless_id
  }

  ingress {
    external_enabled           = true
    allow_insecure_connections = false
    target_port                = 80

    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }

  template {
    min_replicas = 0
    max_replicas = 1

    container {
      name   = "api"
      image  = "mcr.microsoft.com/k8se/quickstart:latest"
      cpu    = 0.25
      memory = "0.5Gi"

      env {
        name        = "API_KEY"
        secret_name = "api-key"
      }
    }
  }

  # L'image est gérée par GitHub Actions, pas par Terraform.
  lifecycle {
    ignore_changes = [template[0].container[0].image]
  }

  depends_on = [
    azapi_resource_action.env_standard,
    azurerm_role_assignment.app_acr_pull,
    azurerm_role_assignment.app_coffre,
  ]
}
