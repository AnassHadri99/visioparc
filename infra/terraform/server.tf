data "aws_ssm_parameter" "ubuntu" {
  name = "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"
}

resource "aws_instance" "server" {
  ami                    = data.aws_ssm_parameter.ubuntu.insecure_value
  instance_type          = var.instance_type
  subnet_id              = aws_subnet.public.id
  vpc_security_group_ids = [aws_security_group.server.id]
  iam_instance_profile   = aws_iam_instance_profile.server.name
  user_data = templatefile("${path.module}/user-data.sh", {
    region    = var.region
    parameter = local.kubeconfig_parameter
  })

  metadata_options {
    http_tokens                 = "required"
    http_put_response_hop_limit = 2 # MLflow, dans un pod, utilise le role de la VM pour S3
  }

  root_block_device {
    volume_type = "gp3"
    volume_size = 30
    encrypted   = true
  }

  # L'installation a besoin d'Internet et des droits SSM.
  depends_on = [aws_route_table_association.public, aws_iam_role_policy.server]

  lifecycle {
    ignore_changes = [ami] # une nouvelle image Ubuntu ne doit pas recreer la VM
  }

  tags = { Name = "visioparc" }
}

# Adresse stable, meme apres un arret de la VM.
resource "aws_eip" "server" {
  domain   = "vpc"
  instance = aws_instance.server.id
}

resource "aws_s3_bucket" "storage" {
  bucket_prefix = "visioparc-"
  force_destroy = true # terraform destroy supprime aussi les donnees DVC et MLflow
}

resource "aws_s3_bucket_public_access_block" "storage" {
  bucket                  = aws_s3_bucket.storage.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}
