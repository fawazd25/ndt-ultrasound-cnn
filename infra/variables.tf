variable "region" {
  description = "Région Azure, parmi celles permises par l'abonnement étudiant"
  type        = string
  default     = "germanywestcentral"
}

variable "prefixe" {
  description = "Préfixe des noms de ressources, en minuscules et sans tiret"
  type        = string
  default     = "ndtfawaz"
}
