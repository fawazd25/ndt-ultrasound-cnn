# Qui prévenir. L'adresse vient de terraform.tfvars (ignoré par Git) ou d'un secret GitHub.
resource "azurerm_monitor_action_group" "courriel" {
  name                = "ag-${var.prefixe}"
  resource_group_name = azurerm_resource_group.projet.name
  short_name          = "ndt-api"

  email_receiver {
    name                    = "proprietaire"
    email_address           = var.courriel_alerte
    use_common_alert_schema = true
  }
}

# Une seule erreur 5xx en 5 minutes suffit : l'API ne doit jamais en renvoyer.
resource "azurerm_monitor_metric_alert" "erreurs_5xx" {
  name                = "alerte-${var.prefixe}-5xx"
  resource_group_name = azurerm_resource_group.projet.name
  scopes              = [azurerm_container_app.api.id]
  description         = "L'API a renvoyé au moins une erreur 5xx dans les 5 dernières minutes."
  severity            = 2
  frequency           = "PT1M"
  window_size         = "PT5M"

  criteria {
    metric_namespace = "Microsoft.App/containerapps"
    metric_name      = "Requests"
    aggregation      = "Total"
    operator         = "GreaterThan"
    threshold        = 0

    dimension {
      name     = "statusCodeCategory"
      operator = "Include"
      values   = ["5xx"]
    }
  }

  action {
    action_group_id = azurerm_monitor_action_group.courriel.id
  }
}
