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

# Risque accepté : le coffre est joignable depuis Internet, faute de réseau privé dans ce projet.
# L'accès reste contrôlé par identité et par rôle (RBAC). En production : point de terminaison privé.
#trivy:ignore:AZU-0013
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

  # "moi" change selon qui lance Terraform. Sans cette ligne, un plan lancé par
  # GitHub Actions proposerait de me retirer ce rôle pour se l'attribuer.
  lifecycle {
    ignore_changes = [principal_id]
  }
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

# Créé avec azapi : azurerm 5.16 ne permet pas de choisir le mode, et Azure crée
# alors un environnement express, qui refuse les secrets pointant vers le Key Vault.
resource "azapi_resource" "env" {
  type      = "Microsoft.App/managedEnvironments@2026-07-01"
  name      = "cae-${var.prefixe}"
  location  = azurerm_resource_group.projet.location
  parent_id = azurerm_resource_group.projet.id

  body = {
    properties = {
      environmentMode = "WorkloadProfiles"
      workloadProfiles = [
        {
          name                = "Consumption"
          workloadProfileType = "Consumption"
        }
      ]
      appLogsConfiguration = {
        destination = "log-analytics"
        logAnalyticsConfiguration = {
          customerId = azurerm_log_analytics_workspace.journaux.workspace_id
        }
      }
    }
  }

  # Clé de Log Analytics : envoyée à Azure, mais masquée à l'affichage.
  sensitive_body = {
    properties = {
      appLogsConfiguration = {
        logAnalyticsConfiguration = {
          sharedKey = azurerm_log_analytics_workspace.journaux.primary_shared_key
        }
      }
    }
  }
}

resource "azurerm_container_app" "api" {
  name                         = "ca-${var.prefixe}"
  container_app_environment_id = azapi_resource.env.id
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
    target_port                = 80 # image de démonstration ; la chaîne passe au 8000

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

  # L'image et son port appartiennent à la version de l'application :
  # c'est GitHub Actions qui les change, pas Terraform.
  lifecycle {
    ignore_changes = [
      template[0].container[0].image,
      ingress[0].target_port,
    ]
  }

  depends_on = [
    azurerm_role_assignment.app_acr_pull,
    azurerm_role_assignment.app_coffre,
  ]
}

resource "azurerm_storage_account" "test_blocage" {
  name                            = "ndtfawaztest"
  resource_group_name             = azurerm_resource_group.projet.name
  location                        = azurerm_resource_group.projet.location
  account_tier                    = "Standard"
  account_replication_type        = "LRS"
  allow_nested_items_to_be_public = true
  min_tls_version                 = "TLS1_0"

  network_rules {
    default_action = "Allow"
  }
}
