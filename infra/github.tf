# Identité de GitHub Actions : pas de mot de passe, seulement une relation de confiance.
resource "azurerm_user_assigned_identity" "github" {
  name                = "id-${var.prefixe}-github"
  location            = azurerm_resource_group.projet.location
  resource_group_name = azurerm_resource_group.projet.name
}

# Azure accepte un jeton GitHub seulement s'il vient de ce dépôt ET de la branche main.
# Les nombres sont les identifiants du compte et du dépôt : si quelqu'un reprenait
# ces noms un jour, son jeton serait quand même refusé.
resource "azurerm_federated_identity_credential" "github_main" {
  name                      = "github-main"
  user_assigned_identity_id = azurerm_user_assigned_identity.github.id
  issuer                    = "https://token.actions.githubusercontent.com"
  audience                  = ["api://AzureADTokenExchange"]
  subject                   = "repo:fawazd25@118377722/ndt-ultrasound-cnn@1436119483:ref:refs/heads/main"
}

locals {
  conteneur_etat = "/subscriptions/${data.azurerm_client_config.moi.subscription_id}/resourceGroups/rg-tfstate/providers/Microsoft.Storage/storageAccounts/tfstatefawaz14054/blobServices/default/containers/tfstate"

  # Moindre privilège : chaque droit est limité à la ressource qui en a besoin.
  roles_github = {
    # Lire l'infrastructure pour "terraform plan", sans rien pouvoir modifier.
    lecture = {
      role   = "Reader"
      portee = "/subscriptions/${data.azurerm_client_config.moi.subscription_id}"
    }
    # Lire l'état et y poser un verrou, même pendant un plan.
    etat = {
      role   = "Storage Blob Data Contributor"
      portee = local.conteneur_etat
    }
    # Le plan relit aussi la clé d'API : accès à ce secret seulement, pas à tout le coffre.
    cle_api = {
      role   = "Key Vault Secrets User"
      portee = azurerm_key_vault_secret.cle_api.resource_versionless_id
    }
    # Envoyer des images dans le registre.
    images = {
      role   = "AcrPush"
      portee = azurerm_container_registry.registre.id
    }
    # Changer la version de l'application, et rien d'autre.
    deploiement = {
      role   = "Contributor"
      portee = azurerm_container_app.api.id
    }
  }
}

resource "azurerm_role_assignment" "github" {
  for_each = local.roles_github

  scope                = each.value.portee
  role_definition_name = each.value.role
  principal_id         = azurerm_user_assigned_identity.github.principal_id
}
