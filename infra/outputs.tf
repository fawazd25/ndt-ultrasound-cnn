output "url" {
  description = "Adresse HTTPS de l'application"
  value       = "https://${azurerm_container_app.api.ingress[0].fqdn}"
}

output "registre" {
  description = "Adresse du registre de conteneurs"
  value       = azurerm_container_registry.registre.login_server
}
