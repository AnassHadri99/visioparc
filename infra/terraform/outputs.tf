output "app_url" {
  description = "Variable GitHub APP_URL"
  value       = "http://${aws_eip.server.public_ip}"
}

output "aws_role_arn" {
  description = "Variable GitHub AWS_ROLE_ARN"
  value       = aws_iam_role.github.arn
}

output "instance_id" {
  description = "Variable GitHub INSTANCE_ID"
  value       = aws_instance.server.id
}

output "bucket" {
  description = "Variable GitHub STORAGE_BUCKET et stockage DVC"
  value       = aws_s3_bucket.storage.bucket
}

output "kubeconfig_parameter" {
  value = local.kubeconfig_parameter
}
