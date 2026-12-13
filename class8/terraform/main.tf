resource "lambdalabs_ssh_key" "platform" {
  count      = var.create_ssh_key ? 1 : 0
  name       = var.ssh_key_name
  public_key = var.ssh_public_key

  lifecycle {
    precondition {
      condition     = length(var.ssh_public_key) > 0
      error_message = "create_ssh_key needs ssh_public_key. An empty public key makes Lambda generate a private key and store it in Terraform state."
    }
  }
}

resource "lambdalabs_instance" "gpu" {
  name               = var.instance_name
  region_name        = var.region_name
  instance_type_name = var.instance_type_name
  ssh_key_names      = [var.ssh_key_name]
  file_system_names  = length(var.file_system_names) == 0 ? null : var.file_system_names

  depends_on = [lambdalabs_ssh_key.platform]

  timeouts {
    create = "30m"
  }

  lifecycle {
    precondition {
      condition     = var.node_count == 1
      error_message = "One instance. hostPort and the class 7 tree are on this node."
    }
  }
}
