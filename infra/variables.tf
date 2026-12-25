variable "region" {
  description = "Région Azure, parmi celles permises par l'abonnement étudiant"
  type        = string
  default     = "spaincentral"
}

variable "prefixe" {
  description = "Préfixe des noms de ressources, en minuscules et sans tiret"
  type        = string
  default     = "ndtfawaz"
}

variable "courriel_alerte" {
  description = "Adresse qui reçoit les alertes, à définir dans terraform.tfvars"
  type        = string
  sensitive   = true

  validation {
    condition     = can(regex("^[^@ ]+@[^@ ]+$", var.courriel_alerte))
    error_message = "courriel_alerte doit être une adresse courriel."
  }
}
