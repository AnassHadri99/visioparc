data "aws_caller_identity" "current" {}

locals {
  kubeconfig_parameter     = "/visioparc/kubeconfig"
  kubeconfig_parameter_arn = "arn:aws:ssm:${var.region}:${data.aws_caller_identity.current.account_id}:parameter${local.kubeconfig_parameter}"

  # Depuis le 15 juillet 2026, l'identite d'un nouveau depot GitHub contient ses numeros.
  github_subject = join("", [
    "repo:${var.github_owner}@${var.github_owner_id}",
    "/${var.github_repository}@${var.github_repository_id}",
    ":ref:refs/heads/main",
  ])
}

# --- Droits de la VM ---
resource "aws_iam_role" "server" {
  name = "visioparc-server"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "ec2.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.server.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_role_policy" "server" {
  role = aws_iam_role.server.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = "ssm:PutParameter", Resource = local.kubeconfig_parameter_arn },
      { Effect = "Allow", Action = "s3:ListBucket", Resource = aws_s3_bucket.storage.arn },
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:AbortMultipartUpload"]
        Resource = "${aws_s3_bucket.storage.arn}/mlflow/*"
      },
    ]
  })
}

resource "aws_iam_instance_profile" "server" {
  name = "visioparc-server"
  role = aws_iam_role.server.name
}

# --- Droits de GitHub Actions : identifiants temporaires, aucune cle AWS stockee ---
resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
}

resource "aws_iam_role" "github" {
  name                 = "visioparc-github"
  max_session_duration = 3600
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRoleWithWebIdentity"
      Principal = { Federated = aws_iam_openid_connect_provider.github.arn }
      Condition = {
        StringEquals = {
          "token.actions.githubusercontent.com:aud" = "sts.amazonaws.com"
          "token.actions.githubusercontent.com:sub" = local.github_subject
        }
      }
    }]
  })
}

resource "aws_iam_role_policy" "github" {
  role = aws_iam_role.github.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = "ssm:GetParameter", Resource = local.kubeconfig_parameter_arn },
      {
        Effect = "Allow"
        Action = "ssm:StartSession"
        Resource = [
          aws_instance.server.arn,
          "arn:aws:ssm:${var.region}::document/AWS-StartPortForwardingSession",
        ]
      },
      {
        Effect   = "Allow"
        Action   = ["ssm:TerminateSession", "ssmmessages:OpenDataChannel"]
        Resource = "arn:aws:ssm:${var.region}:${data.aws_caller_identity.current.account_id}:session/*"
      },
      { Effect = "Allow", Action = "s3:ListBucket", Resource = aws_s3_bucket.storage.arn },
      { Effect = "Allow", Action = "s3:GetObject", Resource = "${aws_s3_bucket.storage.arn}/dvc/*" },
    ]
  })
}
