output "url" {
  description = "Adresse HTTPS de l'application"
  value       = "https://${azurerm_container_app.api.ingress[0].fqdn}"
}

output "registre" {
  description = "Adresse du registre de conteneurs"
  value       = azurerm_container_registry.registre.login_server
}

output "github_client_id" {
  description = "Identifiant à mettre dans GitHub (AZURE_CLIENT_ID)"
  value       = azurerm_user_assigned_identity.github.client_id
}
