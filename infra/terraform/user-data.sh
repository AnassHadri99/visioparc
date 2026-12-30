#!/bin/bash
# Execute une fois au premier demarrage. Journal : /var/log/cloud-init-output.log
set -euxo pipefail
# L'adresse publique est attachee juste apres la creation : on attend Internet.
until curl -sf --max-time 5 -o /dev/null https://get.k3s.io; do sleep 5; done
snap install aws-cli --classic
curl --proto '=https' -sfL https://get.k3s.io | INSTALL_K3S_CHANNEL=stable sh -s - --write-kubeconfig-mode 600
until /usr/local/bin/k3s kubectl get nodes | grep -q ' Ready'; do sleep 3; done
# La CI lit ce fichier chiffre pour deployer. set +x : son contenu ne va pas dans le journal.
set +x
/snap/bin/aws ssm put-parameter --region ${region} --name ${parameter} \
  --type SecureString --overwrite --value "$(cat /etc/rancher/k3s/k3s.yaml)" > /dev/null
echo "Installation terminee"
