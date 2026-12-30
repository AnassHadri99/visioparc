data "aws_ssm_parameter" "ubuntu" {
  name = "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"
}

resource "aws_instance" "server" {
  ami                    = data.aws_ssm_parameter.ubuntu.insecure_value
  instance_type          = var.instance_type
  subnet_id              = aws_subnet.public.id
  vpc_security_group_ids = [aws_security_group.server.id]
  iam_instance_profile   = aws_iam_instance_profile.server.name
  # Pas d'adresse publique automatique : seule l'adresse fixe ci-dessous est utilisee.
  associate_public_ip_address = false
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
    # Ne pas recreer la VM pour une nouvelle image Ubuntu ou parce que l'adresse fixe est attachee,
    # ni la redemarrer pour un script qui ne s'execute qu'au premier demarrage.
    ignore_changes = [ami, associate_public_ip_address, user_data]
  }

  tags = { Name = "visioparc" }
}

# Adresse stable, meme apres un arret de la VM.
resource "aws_eip" "server" {
  domain   = "vpc"
  instance = aws_instance.server.id
}

# Journal d'acces non active : bucket prive, sans donnee personnelle, et chaque ecriture
# est deja tracee par Git, DVC et MLflow. A activer pour un vrai client.
resource "aws_s3_bucket" "storage" { # NOSONAR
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

# Toute connexion non chiffree au bucket est refusee.
resource "aws_s3_bucket_policy" "storage" {
  bucket = aws_s3_bucket.storage.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "HttpsUniquement"
      Effect    = "Deny"
      Principal = "*"
      Action    = "s3:*"
      Resource  = [aws_s3_bucket.storage.arn, "${aws_s3_bucket.storage.arn}/*"]
      Condition = { Bool = { "aws:SecureTransport" = "false" } }
    }]
  })
  depends_on = [aws_s3_bucket_public_access_block.storage]
}
