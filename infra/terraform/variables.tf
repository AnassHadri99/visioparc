variable "region" {
  type    = string
  default = "eu-north-1"
}

variable "profile" {
  description = "Profil AWS CLI local"
  type        = string
  default     = "tp-aws"
}

variable "instance_type" {
  description = "8 Go de memoire : k3s, API, MLflow, Prometheus et Grafana"
  type        = string
  default     = "m7i-flex.large"
}

variable "github_owner" {
  type = string
}

variable "github_owner_id" {
  description = "gh api users/<compte> --jq .id"
  type        = number
}

variable "github_repository" {
  type    = string
  default = "visioparc"
}

variable "github_repository_id" {
  description = "gh api repos/<compte>/<depot> --jq .id"
  type        = number
}
